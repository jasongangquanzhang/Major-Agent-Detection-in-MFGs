"""
estimator.py -- the method: estimate f and the beliefs pi from UNLABELED paths X.

    est = Estimator.init_from_train(train.X, dt, pi_pool=True)
    theta = est.fit_unsupervised(train.X, K, ...)   # THE METHOD: alternate pi_step and f_step
    pi = est.identify(test.X)                       # new paths: f frozen, pi_step from uniform
    est.nll(data, pi)                               # NLL per agent per transition

    est.fit_supervised(train, n_steps, ...)         # DIAGNOSTIC (e1-e4): f_step only, with given
                                                    # beliefs (e.g. the true one-hot), to test what
                                                    # f can learn and identify

Two basic steps, used by every procedure above:
    f_step  : pi fixed, Adam steps on f.  Batch of (path r, time t); input X_t, belief(pi_r), t/S;
              loss -log N(X_{t+1}; mu, sig^2).  (transition step)
    pi_step : f frozen, Adam steps on theta, pi = softmax(theta); maximize J(pi) - lam*H(pi)/log n,
              J = f's log-lik of the path on a random subset of time steps.  (identity step)

No labels and no true model in here. Scoring is eval.py's job.
"""

import math
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch

from model import HALF_LOG_2PI, LinearNet, PoolNet, compute_stats


def gauss_lp(y, mu, sig):
    """log N(y; mu, sig^2), elementwise."""
    return -torch.log(sig) - 0.5 * ((y - mu) / sig) ** 2 - HALF_LOG_2PI


# ============================================================================
# Data
# ============================================================================
@dataclass
class PathData:
    """
    X     : (Nsim, Ndt, n) float32, time-major: X[r, t] = states of all n agents of path r at time t
    pi    : (Nsim, n)    one belief per path, chosen by the caller (true one-hot, uniform, softmax(theta), ...)
    """
    X: torch.Tensor
    pi: torch.Tensor

    @classmethod
    def from_numpy(cls, X, pi=None, device='cpu'):
        """X (P, n, L) agent-major numpy -> time-major float32. pi (P, n), default uniform."""
        X = np.asarray(X)
        P, n, _ = X.shape
        pi = np.full((P, n), 1.0 / n) if pi is None else np.asarray(pi)
        return cls(torch.as_tensor(np.ascontiguousarray(X.transpose(0, 2, 1)), dtype=torch.float32,
                                   device=device),
                   torch.as_tensor(pi, dtype=torch.float32, device=device))


# ============================================================================
# Calibrated beliefs (optional input transform for training)
# ============================================================================
def calibrated_beliefs(pi, gen, p_spike=0.3, p_subset=0.35, beta=(0.01, 10.0), floor=None,
                       gap=(1e-4, 0.1)):
    """
    pi (B, n) -> random calibrated beliefs pi' (B, n), same device, with P(major = j | pi') = pi'_j.
    Never produces an exact one-hot (real pi = softmax(theta) never reaches 1).
      0. k ~ Categorical(pi[b])                         the hypothesized major of each row
      1. shape p: near-one-hot (p_spike) | uniform on m slots, m log-uniform in 1..n (p_subset)
                  | softmax(beta * z), beta log-uniform in `beta` (rest)
         near-one-hot: (1-g)*one-hot + g/n, g log-uniform in `gap` -> peak ~ 1-g (0.9 .. 0.9999)
         floor=(lo, hi): subset rows become  a*(uniform on m) + (1-a)/n,  a log-uniform in [lo, hi]
                         (spikes on a flat floor). None -> a = 1.
         any subset row that is still exactly one-hot (m = 1, no floor) also gets the g/n floor.
      2. slot s ~ Categorical(p)
      3. random agent -> slot assignment, swapped so that agent k sits in slot s;  pi'_j = p[slot(j)]
    """
    dev = pi.device
    B, n = pi.shape
    k = torch.multinomial(pi.detach().cpu(), 1, generator=gen).squeeze(1)
    u = torch.rand(B, generator=gen)
    m = torch.exp(torch.rand(B, generator=gen) * math.log(n)).floor().clamp(1, n)
    m[u < p_spike] = 1
    p_sub = (torch.arange(n)[None, :] < m[:, None]).float() / m[:, None]
    if floor is not None:
        la, lb = math.log(floor[0]), math.log(floor[1])
        a = torch.exp(la + (lb - la) * torch.rand(B, generator=gen))
        a[u < p_spike] = 1.0                                         # spike rows get their floor from `gap`
        p_sub = a[:, None] * p_sub + (1 - a[:, None]) / n
    lg0, lg1 = math.log(gap[0]), math.log(gap[1])
    g = torch.exp(lg0 + (lg1 - lg0) * torch.rand(B, generator=gen))
    oh = p_sub.max(dim=1).values >= 1.0                              # rows that are still exactly one-hot
    p_sub[oh] = (1 - g[oh, None]) * p_sub[oh] + g[oh, None] / n
    lb0, lb1 = math.log(beta[0]), math.log(beta[1])
    b = torch.exp(lb0 + (lb1 - lb0) * torch.rand(B, generator=gen))
    p_sm = torch.softmax(b[:, None] * torch.randn(B, n, generator=gen), dim=1)
    p = torch.where((u >= p_spike + p_subset)[:, None], p_sm, p_sub)
    s = torch.multinomial(p, 1, generator=gen).squeeze(1)
    perm = torch.argsort(torch.rand(B, n, generator=gen), dim=1)     # perm[b, slot] = agent
    rows = torch.arange(B)
    pos_k = (perm == k[:, None]).float().argmax(dim=1)
    other = perm[rows, s].clone()
    perm[rows, s] = k
    perm[rows, pos_k] = other
    return torch.zeros(B, n).scatter_(1, perm, p).to(dev)


def noisy_beliefs(pi, gen, eps=(0.0, 0.5), **kw):
    """
    Calibrated beliefs built around a possibly WRONG agent (simulates over-confident pi).
      per row: e = eps (float) or e ~ U(eps[0], eps[1]);  q = (1-e)*pi + e*(1-pi)/(n-1)
      then calibrated_beliefs(q, **kw):  k = pi's agent w.p. 1-e, a random other agent w.p. e
    With pi = true one-hot: P(true major = j | pi') = (1-e)*pi'_j + e*(1-pi'_j)/(n-1).  e = 0 -> calibrated_beliefs.
    """
    B, n = pi.shape
    if isinstance(eps, (tuple, list)):
        e = eps[0] + (eps[1] - eps[0]) * torch.rand(B, generator=gen)
    else:
        e = torch.full((B,), float(eps))
    e = e.to(pi.device)[:, None]
    q = (1 - e) * pi + e * (1 - pi) / (n - 1)
    return calibrated_beliefs(q, gen, **kw)


# ============================================================================
# Estimator
# ============================================================================
class Estimator:
    """Holds f (self.net) and the random generator used by every step (self.gen)."""

    def __init__(self, stats, d=32, hidden=64, n_seeds=2, device='cpu', seed=0, pi_pool=False,
                 linear=False, arch='pool', rank=8, lin_pi_n=True):
        """arch='pool': PoolNet (linear=True: no GELU);  arch='lin': LinearNet (linear in the states)."""
        self.cfg = dict(stats=stats, d=d, hidden=hidden, n_seeds=n_seeds, seed=seed, pi_pool=pi_pool,
                        linear=linear, arch=arch, rank=rank, lin_pi_n=lin_pi_n)
        self.device = torch.device(device)
        torch.manual_seed(seed)                                     # initial weights of f
        if arch == 'pool':
            net = PoolNet(stats, d=d, n_seeds=n_seeds, hidden=hidden, pi_pool=pi_pool, linear=linear)
        elif arch == 'lin':
            net = LinearNet(stats, hidden=hidden, rank=rank, pi_n=lin_pi_n)
        else:
            raise ValueError(f"arch must be 'pool' or 'lin', got {arch!r}")
        self.net = net.to(self.device)
        self.gen = torch.Generator().manual_seed(seed)              # all sampling (CPU generator)

    @classmethod
    def init_from_train(cls, X, dt, **kw):
        """New f whose scale constants come from the training paths X (P, L, n). No labels."""
        return cls(compute_stats(X, dt), **kw)

    def save(self, path):
        torch.save({'cfg': self.cfg, 'state': self.net.state_dict()}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        est = cls(**ck['cfg'], device=device)
        est.net.load_state_dict(ck['state'])
        return est

    # ------------------------------------------------------------- basic steps
    def f_step(self, X, pi, opt, n_steps, batch_size, belief=None):
        """
        pi fixed. n_steps Adam steps on f with the optimizer opt (kept by the caller).
        X (P, L, n) time-major, pi (P, n). belief(pi_rows, gen) -> input beliefs (None: pi itself).
        Returns the mean training NLL over the steps.
        """
        P, L, n = X.shape
        S = L - 1
        self.net.train()
        tot = 0.0
        for _ in range(n_steps):
            r = torch.randint(P, (batch_size,), generator=self.gen).to(self.device)
            t = torch.randint(S, (batch_size,), generator=self.gen).to(self.device)
            pi_in = pi[r] if belief is None else belief(pi[r], self.gen)
            mu, sig = self.net(X[r, t], pi_in, t.float() / S)
            loss = -gauss_lp(X[r, t + 1], mu, sig).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        return tot / n_steps

    def pi_step(self, X, theta, opt, n_steps, lam, ramp=False, time_batch=128, chunk=4):
        """
        f frozen. n_steps Adam steps on theta (P, n) with the optimizer opt (kept by the caller):
            maximize  J_r(pi_r) - lam_s * H(pi_r) / log n,   pi_r = softmax(theta_r)
            J_r   = (S/Tp) * sum over Tp random time steps and all agents of log N(x_{t+1}; mu, sig^2)
            lam_s = lam * min(1, s / (n_steps/2)) if ramp, else lam
        chunk: paths per forward pass (memory only).
        TODO(open question): uniform time subsampling may be noisy if the signal sits near terminal time.
        """
        P, L, n = X.shape
        S = L - 1
        log_n = math.log(n)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()
        try:
            for s in range(n_steps):
                lam_s = lam * min(1.0, s / max(1, n_steps // 2)) if ramp else lam
                Tp = S if time_batch is None else min(time_batch, S)
                tidx = torch.randperm(S, generator=self.gen)[:Tp].to(self.device)
                tau = tidx.float() / S
                opt.zero_grad()
                for r0 in range(0, P, chunk):
                    r1 = min(r0 + chunk, P)
                    c = r1 - r0
                    pi = torch.softmax(theta[r0:r1], dim=1)                  # (c, n)
                    x, y = X[r0:r1][:, tidx], X[r0:r1][:, tidx + 1]          # (c, Tp, n)
                    mu, sig = self.net(x.reshape(c * Tp, n),
                                       pi[:, None, :].expand(c, Tp, n).reshape(c * Tp, n),
                                       tau.repeat(c))
                    J = gauss_lp(y.reshape(c * Tp, n), mu, sig).view(c, Tp * n).sum(1) * (S / Tp)
                    H = -(pi * torch.log(pi + 1e-12)).sum(1) / log_n
                    (-(J - lam_s * H).sum()).backward()
                opt.step()
        finally:
            for p in self.net.parameters():
                p.requires_grad_(True)

    def init_theta(self, P, n, theta_noise=0.01):
        """Near-uniform starting logits: theta_noise * N(0, I)."""
        return (torch.randn(P, n, generator=self.gen) * theta_noise).to(self.device).requires_grad_(True)

    # -------------------------------------------------------------- procedures
    def fit_unsupervised(self, X, K, n_id, n_env, lam=0.0, batch_size=256, lr=1e-3, id_lr=0.05,
                         theta_noise=0.01, time_batch=128, floor=(0.01, 1.0), callback=None):
        """
        THE METHOD. X (P, L, n) unlabeled training paths. One theta_r per path, near-uniform start.
        K rounds of
            pi_step : n_id steps on theta, lam fixed (no ramp)
            f_step  : n_env steps on f, input beliefs = calibrated_beliefs around k ~ Categorical(pi_r)
        Both Adam optimizers persist across rounds.
        callback(k, pi, nll) after each round (logging only; pi (P, n) tensor).
        Returns theta (P, n) tensor; pi_train = softmax(theta).
        """
        P, _, n = X.shape
        theta = self.init_theta(P, n, theta_noise)
        opt_theta = torch.optim.Adam([theta], lr=id_lr)
        opt_f = torch.optim.Adam(self.net.parameters(), lr=lr)
        belief = partial(noisy_beliefs, eps=0.0, floor=floor)          # = calibrated_beliefs(pi_r)
        for k in range(1, K + 1):
            self.pi_step(X, theta, opt_theta, n_id, lam, ramp=False, time_batch=time_batch)
            pi = torch.softmax(theta.detach(), dim=1)
            nll = self.f_step(X, pi, opt_f, n_env, batch_size, belief)
            if callback is not None:
                callback(k, pi, nll)
        return theta.detach()

    def identify(self, X, n_steps=150, lam=0.0, lr=0.05, theta_noise=0.01, time_batch=128):
        """New paths X (P, L, n), f frozen: pi_step from near-uniform, lam ramped. Returns pi numpy."""
        P, _, n = X.shape
        theta = self.init_theta(P, n, theta_noise)
        self.pi_step(X, theta, torch.optim.Adam([theta], lr=lr), n_steps, lam, ramp=True,
                     time_batch=time_batch)
        return torch.softmax(theta.detach(), dim=1).cpu().numpy()

    def fit_supervised(self, data: PathData, n_steps, batch_size=256, lr=1e-3, belief=None,
                       log_every=2000):
        """DIAGNOSTIC. f_step only, with the GIVEN beliefs data.pi (e.g. the true one-hot)."""
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        t0 = time.time()
        for done in range(0, n_steps, log_every):
            nll = self.f_step(data.X, data.pi, opt, min(log_every, n_steps - done), batch_size, belief)
            print(f"  step {min(done + log_every, n_steps):6d}  train_nll {nll:.6f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # ----------------------------------------------------------------- measure
    @torch.no_grad()
    def nll(self, data: PathData, pi=None, per_path=False):
        """
        Average negative log-lik per transition per agent, over all paths and all time steps,
        with beliefs pi (P, n) (default: data.pi). per_path=True returns a (P,) numpy array.
        """
        self.net.eval()
        pi = data.pi if pi is None else pi
        P, L, n = data.X.shape
        S = L - 1
        tau = torch.arange(S, device=self.device, dtype=torch.float32) / S
        out = np.zeros(P)
        for r in range(P):
            mu, sig = self.net(data.X[r, :S], pi[r:r + 1].expand(S, n), tau)
            out[r] = -gauss_lp(data.X[r, 1:], mu, sig).mean().item()
        return out if per_path else float(out.mean())
