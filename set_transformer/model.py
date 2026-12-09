import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
# softplus^{-1}(1):  softplus(_SP1) = log(1 + e^{_SP1}) = log(1 + (e - 1)) = 1.
# Added inside the sigma head so that a zero raw output gives sigma = s_scale exactly.
_SP1 = math.log(math.e - 1.0)


def _mlp(d_in, hidden, d_out):
    """
    Two-hidden-layer GELU MLP:  d_in -> hidden -> hidden -> d_out.

    The LAST layer (weight and bias) is zero-initialized, so at init the network outputs exactly 0
    for every input. Inside PoolNet this means drift = 0 and sigma = s_scale, i.e. the untrained
    model is a pure random walk  x_{t+1} = x_t + s_scale * eps  whose step size already matches the
    empirical increment std. Training starts from this sensible baseline instead of random outputs.
    """
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(),
                        nn.Linear(hidden, hidden), nn.GELU(),
                        nn.Linear(hidden, d_out))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


# ============================================================================
# 0. Scale constants (from the train paths, no labels)
# ============================================================================
def compute_stats(X, dt, n_paths=10):
    """
    Scale constants for PoolNet, from the first n_paths of X (Nsim, Ndt, n) only. No labels.
      x_mean, x_std : standardize the input states
      b_scale       : std of a fitted linear drift  inc/dt ~ a + b*x + c*xbar  (unit of the drift output)
      s_scale       : std of one-step increments                              (sigma at init)
    """
    X = np.asarray(X[:n_paths].cpu() if torch.is_tensor(X) else X[:n_paths], dtype=np.float64)
    inc = np.diff(X, axis=1)                                          # (Nsim', S, n)
    xt = X[:, :-1]
    xbar = np.broadcast_to(xt.mean(axis=2, keepdims=True), xt.shape)
    A = np.stack([np.ones(xt.size), xt.ravel(), xbar.ravel()], axis=1)
    coef, *_ = np.linalg.lstsq(A, (inc / dt).ravel(), rcond=None)
    return {'dt': float(dt), 'x_mean': float(X.mean()), 'x_std': max(float(X.std()), 1e-6),
            'b_scale': max(float((A @ coef).std()), 1e-3), 's_scale': float(inc.std())}


# ============================================================================
# 1. The model
# ============================================================================
class PoolNet(nn.Module):
    """
    One-step transition: x_{t+1,j} ~ N(mu_j, sig_j^2) given (X_t, pi, t/T).

      x (B,n), pi (B,n)
        └─ embed (per agent, shared)      h     (B,n,d)
             └─ PMA: S seeds attend over agents → g (B,S*d)    [crowd summary, order-free]
        [h_j, g, tau] per agent ─ head ─→ out (B,n,2)
        mu = x + dt*b_scale*out0,   sig = s_scale*softplus(out1 + _SP1)
    """

    def __init__(self, stats, d=32, n_seeds=2, hidden=64, pi_pool=False):
        """
        pi_pool=True adds a belief-weighted pooling channel next to the PMA summary:
            g_pi = sum_j pi_j * W_pi h_j        (B, d), LINEAR in pi
        and feeds [h_j, g, g_pi, tau] to the head. The PMA can only weight agents through the raw
        number pi_j inside h_j; g_pi moves toward agent j as soon as pi_j grows, even near uniform.
        pi_pool=False is the original model (old checkpoints load unchanged).
        """
        super().__init__()
        self.pi_pool = bool(pi_pool)
        # fixed scale constants (from compute_stats)
        self.dt = float(stats['dt'])
        self.x_mean, self.x_std = float(stats['x_mean']), float(stats['x_std'])    # standardize x -> z
        self.b_scale = float(stats['b_scale'])   # typical drift size: out0 = 1 means one typical drift
        self.s_scale = float(stats['s_scale'])   # std of one-step increments: sigma at init
        # 1. embed: (z_j, pi_j) -> h_j
        self.embed = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        # 2. PMA: S seeds as queries, agents as keys/values
        self.seeds = nn.Parameter(torch.randn(n_seeds, d) / math.sqrt(d))
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.log_temp = nn.Parameter(torch.zeros(()))   # learnable attention sharpness
        # 2b. optional belief-weighted pooling
        if self.pi_pool:
            self.Wpi = nn.Linear(d, d, bias=False)
        # 3. head: [h_j, g, (g_pi), tau] -> (drift, sigma)
        self.head = _mlp(d + n_seeds * d + (d if self.pi_pool else 0) + 1, hidden, 2)
        self.last_att = None

    def forward(self, x, pi, tau):
        B, n = x.shape
        # 1. embed
        z = (x - self.x_mean) / self.x_std
        h = self.embed(torch.stack([z, pi], dim=-1))                          # (B, n, d)
        # 2. PMA
        q = self.Wq(self.seeds)                                               # (S, d)
        k, v = self.Wk(h), self.Wv(h)                                         # (B, n, d)
        scale = self.log_temp.exp() / math.sqrt(h.shape[-1])
        att = torch.softmax(torch.einsum('sd,bnd->bsn', q, k) * scale, dim=-1)   # att[b,s,j] = softmax_j(⟨q_s, k[b,j]⟩·scale), Σ_j = 1 -> (B, S, n) 
        self.last_att = att.detach()                                          # copy for plots, no grad
        g = torch.einsum('bsn,bnd->bsd', att, v).reshape(B, -1)               # g[b,s] = Σ_j att[b,s,j]·v[b,j], then concat S -> (B, S*d)
        # 3. head: broadcast g (and g_pi) and tau to every agent
        parts = [h, g[:, None, :].expand(-1, n, -1)]
        if self.pi_pool:
            g_pi = torch.einsum('bn,bnd->bd', pi, self.Wpi(h))                # Σ_j pi_j W_pi h_j -> (B, d)
            parts.append(g_pi[:, None, :].expand(-1, n, -1))
        parts.append(tau[:, None, None].expand(-1, n, 1))
        feat = torch.cat(parts, dim=-1)                                       # (B, n, d+S*d[+d]+1)
        out = self.head(feat)                                                 # (B, n, 2)
        mu = x + self.dt * self.b_scale * out[..., 0]
        sig = self.s_scale * F.softplus(out[..., 1] + _SP1) + 1e-8
        return mu, sig

