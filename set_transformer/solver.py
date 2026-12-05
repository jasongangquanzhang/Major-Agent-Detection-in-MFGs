"""
nn_solver_B.py -- unsupervised major-agent detection with a learned transition model (model B).

Latent-variable model over M realizations
  - each realization r has its own unknown identity   pi_r = softmax(theta_r)   (N+1 agents)
  - all realizations share one transition network      f_phi(X_t, pi, t) -> (mu_{t+1}, sigma_{t+1})

fit():  alternate on the TRAIN realizations
  identity step : phi frozen, update every theta_r on its own realization
                  loss = sum_r [ -J_r(pi_r) + lam * H(pi_r) / log(N+1) ]
  env step      : theta frozen, random (r, t) batches with pi = current pi_r (detached),
                  Gaussian NLL -> phi
  validation    : phi frozen, identity step only on the VAL realizations; keep the checkpoint
                  with the best label-free score (fitted log-lik per transition)
test(): phi frozen, identity step only on the TEST realizations, report and plot.

Ground-truth majors are NEVER used in a gradient or in model selection. They appear only in
columns/keys ending in _LOG (training diagnostics) and in test() (reporting accuracy).
"""

import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from oracle import PathSet, oracle_enum_loglik

HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
# softplus^{-1}(1):  softplus(_SP1) = log(1 + e^{_SP1}) = log(1 + (e - 1)) = 1.
# Added inside the sigma head so that a zero raw output gives sigma = s_scale exactly.
_SP1 = math.log(math.e - 1.0)


def _gauss_lp(y, mu, sig):
    """log N(y; mu, sig^2) = -log(sig) - (y - mu)^2 / (2 sig^2) - 0.5 log(2π), elementwise."""
    return -torch.log(sig) - 0.5 * ((y - mu) / sig) ** 2 - HALF_LOG_2PI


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

    def __init__(self, stats, d=32, n_seeds=2, hidden=64):
        super().__init__()
        # fixed scale constants (from _stats_from)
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
        # 3. head: [h_j, g, tau] -> (drift, sigma)
        self.head = _mlp(d + n_seeds * d + 1, hidden, 2)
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
        # 3. head: broadcast g and tau to every agent
        feat = torch.cat([h, g[:, None, :].expand(-1, n, -1),
                          tau[:, None, None].expand(-1, n, 1)], dim=-1)       # (B, n, d+S*d+1)
        out = self.head(feat)                                                 # (B, n, 2)
        mu = x + self.dt * self.b_scale * out[..., 0]
        sig = self.s_scale * F.softplus(out[..., 1] + _SP1) + 1e-8
        return mu, sig


# ============================================================================
# 2. The estimator
# ============================================================================
class MajorAgentNN:
    """
    Hyperparameters
      d, hidden, n_seeds      : PoolNet size
      lr_phi, batch_size      : env step (Adam on phi, (r, t) pairs per step)
      lr_theta                : identity step (Adam on theta)
      lam_entropy, lam_start, lam_ramp_iters
                              : entropy weight, linearly ramped lam_start -> lam_entropy over
                                lam_ramp_iters training iterations (same form/scale as summer:
                                J is a SUM over transitions, H normalized to [0, 1];
                                lam > 0 pushes pi toward one-hot)
      theta_noise             : std of the random theta init (breaks exact symmetry)
      id_time_batch           : time steps per realization per identity step (None = all 512);
                                J is rescaled to the full path so lam keeps its meaning
      id_chunk                : realizations per forward pass in the identity step (memory)
      env_pi                  : what the env step feeds to f as pi
                                'soft'       : the current pi_r itself (original behavior)
                                'calibrated' : k ~ pi_r, then a random calibrated belief around k
                                               (see _sample_beliefs), so f learns pi_j = P(j is major)
      belief_p_onehot, belief_p_subset, belief_beta
                              : shape mix of the calibrated beliefs (only for env_pi='calibrated'):
                                P(one-hot), P(uniform on a random subset, size log-uniform in 1..n),
                                rest softmax(beta * z) with beta log-uniform in belief_beta
    """

    def __init__(self, mfg, d=32, hidden=64, n_seeds=2,
                 lr_phi=1e-3, batch_size=256,
                 lr_theta=0.05, lam_entropy=110.0, lam_start=0.0, lam_ramp_iters=20,
                 theta_noise=0.01, id_time_batch=128, id_chunk=4,
                 env_pi='soft', belief_p_onehot=0.3, belief_p_subset=0.35, belief_beta=(0.01, 10.0),
                 device=None, seed=0, out_dir='result_nnB'):
        assert env_pi in ('soft', 'calibrated')
        self.mfg = mfg
        self.hp = dict(d=d, hidden=hidden, n_seeds=n_seeds, lr_phi=lr_phi, batch_size=batch_size,
                       lr_theta=lr_theta, lam_entropy=lam_entropy, lam_start=lam_start,
                       lam_ramp_iters=lam_ramp_iters, theta_noise=theta_noise,
                       id_time_batch=id_time_batch, id_chunk=id_chunk,
                       env_pi=env_pi, belief_p_onehot=belief_p_onehot,
                       belief_p_subset=belief_p_subset, belief_beta=tuple(belief_beta), seed=seed)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self._gen = torch.Generator().manual_seed(seed)
        self.net, self.stats = None, None
        self.theta_train = None
        self.history = []
        self._cache = {}

    # ------------------------------------------------------------------ setup
    def _stats_from(self, train: PathSet):
        """Scale constants for PoolNet, from train.X only (first <=10 paths, no labels, no true xbar)."""
        dt = self.mfg.dt
        X = train.X[: min(len(train), 10)]                                    # (P', n, L)
        inc = np.diff(X, axis=2)                                              # x_{t+1} - x_t
        xt = X[:, :, :-1]                                                     # x_t
        xbar = np.broadcast_to(xt.mean(axis=1, keepdims=True), xt.shape)     # empirical cross-agent mean
        # least squares: inc/dt ≈ a + b·x_t + c·xbar_t  ->  fitted drift A @ coef
        A = np.stack([np.ones(xt.size), xt.ravel(), xbar.ravel()], axis=1)
        coef, *_ = np.linalg.lstsq(A, (inc / dt).ravel(), rcond=None)
        # x_mean, x_std = mean/std of x;  b_scale = std(fitted drift);  s_scale = std(inc)
        return {'dt': dt, 'x_mean': float(X.mean()), 'x_std': max(float(X.std()), 1e-6),
                'b_scale': max(float((A @ coef).std()), 1e-3), 's_scale': float(inc.std())}

    def _build_net(self):
        """New PoolNet (phi) with reproducible init."""
        torch.manual_seed(self.hp['seed'])
        return PoolNet(self.stats, d=self.hp['d'], n_seeds=self.hp['n_seeds'],
                       hidden=self.hp['hidden']).to(self.device)

    def _dev(self, data: PathSet):
        """(P, L, n) float32 time-major tensor + major indices (labels: logging/eval only)."""
        key = id(data)                                                        # cached per PathSet object
        if key not in self._cache:
            # (P, n, L) -> (P, L, n): Xt[r, t] = all agents at time t = one PoolNet input row
            Xt = np.ascontiguousarray(data.X.transpose(0, 2, 1))
            self._cache[key] = (torch.as_tensor(Xt, dtype=torch.float32, device=self.device),
                                torch.as_tensor(data.major, dtype=torch.long, device=self.device))
        return self._cache[key]

    def _set_phi_trainable(self, flag):
        """Freeze (False) / unfreeze (True) phi; frozen during identity steps."""
        for p in self.net.parameters():
            p.requires_grad_(flag)

    def _init_theta(self, P, n):
        """theta (P, n) logits, one row per realization; theta ~ N(0, noise^2) -> pi = softmax(theta) ≈ uniform 1/n."""
        th = torch.randn(P, n, generator=self._gen) * self.hp['theta_noise']
        return th.to(self.device).requires_grad_(True)

    def _lam(self, frac):
        """lam(frac) = lam_start + clip(frac, 0, 1)·(lam_entropy - lam_start): linear ramp, then flat."""
        a = min(1.0, max(0.0, frac))
        return self.hp['lam_start'] + a * (self.hp['lam_entropy'] - self.hp['lam_start'])

    # --------------------------------------------------------- identity step
    def _identity_objective(self, Xd, theta, lam, time_batch, backward):
        """
        For every realization r: J_r = sum_{t,i} log N(x_{t+1}; mu, sigma^2) with pi_r = softmax(theta_r),
        on a random subset of time steps rescaled to the full path. If backward, accumulates
        d/dtheta of sum_r [ -J_r + lam * H_r ] into theta.grad.
        returns J (P,) float64 and H (P,) on the device (detached).
        """
        P, L, n = Xd.shape
        S = L - 1                                                      # number of transitions t -> t+1
        # time subsample: same random Tp of the S transitions for all realizations (fresh each call)
        # TODO(open question): MFG behavior may change near terminal time T; uniform subsampling is
        # unbiased but may be noisy if late steps carry most of the signal. Keep as-is until experiments
        # (e.g. compare id_time_batch=None vs 128) say otherwise.
        if time_batch is None or time_batch >= S:
            tidx = torch.arange(S, device=self.device)
        else:
            tidx = torch.randperm(S, generator=self._gen)[:time_batch].to(self.device)
        Tp = len(tidx)
        scale = S / Tp                                                 # J ≈ (S/Tp)·Σ_{t∈tidx}: unbiased for the full-path sum
        tau = tidx.float() / S
        log_n = math.log(n)
        J_all = torch.zeros(P, dtype=torch.float64, device=self.device)
        H_all = torch.zeros(P, device=self.device)
        for r0 in range(0, P, self.hp['id_chunk']):                    # chunks of realizations (memory only)
            r1 = min(r0 + self.hp['id_chunk'], P)
            c = r1 - r0
            x = Xd[r0:r1][:, tidx]                                     # (c, Tp, n)
            y = Xd[r0:r1][:, tidx + 1]
            pi = torch.softmax(theta[r0:r1], dim=1)                    # (c, n)  one pi_r per realization
            # flatten (c, Tp) into one batch; pi_r is copied to every time step of realization r
            mu, sig = self.net(x.reshape(c * Tp, n),
                               pi[:, None, :].expand(c, Tp, n).reshape(c * Tp, n),
                               tau.repeat(c))
            lp = _gauss_lp(y.reshape(c * Tp, n), mu, sig).view(c, Tp, n)
            J = lp.double().sum(dim=(1, 2)) * scale                    # J_r = (S/Tp)·Σ_t Σ_j log N(y; mu, sig^2)
            H = -(pi * torch.log(pi + 1e-12)).sum(dim=1) / log_n       # H_r = -Σ_j pi_j log pi_j / log n ∈ [0, 1]
            if backward:
                # loss = Σ_r (-J_r + lam·H_r); phi frozen -> grad goes to theta only, accumulates over chunks
                (-(J - lam * H.double()).sum()).backward()
            J_all[r0:r1] = J.detach()
            H_all[r0:r1] = H.detach()
        return J_all, H_all

    def identify(self, data: PathSet, n_steps=150, verbose=False):
        """
        phi frozen; fit a fresh theta for every realization in `data` (no labels).
        Entropy weight ramps lam_start -> lam_entropy over the first half of the steps.
        returns pi (P, n), J (P,) full-path log-lik at the final pi, H (P,)   [numpy]
        """
        self._set_phi_trainable(False)
        self.net.eval()
        Xd, _ = self._dev(data)
        P, L, n = Xd.shape
        theta = self._init_theta(P, n)
        opt = torch.optim.Adam([theta], lr=self.hp['lr_theta'])
        for s in range(n_steps):
            lam = self._lam(s / max(1, n_steps // 2))
            opt.zero_grad()
            self._identity_objective(Xd, theta, lam, self.hp['id_time_batch'], backward=True)
            opt.step()
            if verbose and (s % 25 == 0 or s == n_steps - 1):
                pi = torch.softmax(theta.detach(), 1)
                print(f"    identify step {s:4d}  mean max_pi {pi.max(1).values.mean().item():.3f}", flush=True)
        with torch.no_grad():
            J, H = self._identity_objective(Xd, theta.detach(), self.hp['lam_entropy'],
                                            None, backward=False)
            pi = torch.softmax(theta.detach(), dim=1)
        return pi.cpu().numpy(), J.cpu().numpy(), H.cpu().numpy()

    # -------------------------------------------------------------- env step
    def _sample_beliefs(self, k, n):
        """
        Calibrated random beliefs: k (B,) hypothesized majors -> pi (B, n) with P(major = j | pi) = pi_j.
          1. shape p in simplex: one-hot | uniform on m slots (m log-uniform in 1..n) | softmax(beta*z)
          2. slot s ~ Categorical(p)
          3. random agent->slot assignment, then swap so that agent k sits in slot s; pi_j = p[slot(j)]
        Since k lands in slot s with prob p_s and all other placements are uniform, pi is calibrated.
        """
        g, hp = self._gen, self.hp
        k = k.cpu()
        B = k.shape[0]
        u = torch.rand(B, generator=g)
        # 1. shapes
        m = torch.exp(torch.rand(B, generator=g) * math.log(n)).floor().clamp(1, n)
        m[u < hp['belief_p_onehot']] = 1
        p_sub = (torch.arange(n)[None, :] < m[:, None]).float() / m[:, None]        # (B, n)
        lb0, lb1 = math.log(hp['belief_beta'][0]), math.log(hp['belief_beta'][1])
        beta = torch.exp(lb0 + (lb1 - lb0) * torch.rand(B, generator=g))
        p_sm = torch.softmax(beta[:, None] * torch.randn(B, n, generator=g), dim=1)
        use_sm = u >= hp['belief_p_onehot'] + hp['belief_p_subset']
        p = torch.where(use_sm[:, None], p_sm, p_sub)
        # 2. slot of the hypothesized major
        s = torch.multinomial(p, 1, generator=g).squeeze(1)                         # (B,)
        # 3. perm[b, i] = agent in slot i; put k into slot s
        perm = torch.argsort(torch.rand(B, n, generator=g), dim=1)
        rows = torch.arange(B)
        pos_k = (perm == k[:, None]).float().argmax(dim=1)
        a = perm[rows, s].clone()
        perm[rows, s] = k
        perm[rows, pos_k] = a
        pi = torch.zeros(B, n).scatter_(1, perm, p)
        return pi.to(self.device)

    def _env_steps(self, Xd, theta, n_steps, opt_phi):
        """
        random (r, t) batches, Gaussian NLL -> phi. Input pi per sample:
          env_pi='soft'       : pi_r (detached)
          env_pi='calibrated' : k ~ Categorical(pi_r), then pi' = _sample_beliefs(k)
        """
        P, L, n = Xd.shape
        S = L - 1
        pi_all = torch.softmax(theta.detach(), dim=1)
        B = self.hp['batch_size']
        tot = 0.0
        for _ in range(n_steps):
            p = torch.randint(P, (B,), generator=self._gen).to(self.device)
            t = torch.randint(S, (B,), generator=self._gen).to(self.device)
            x, y = Xd[p, t], Xd[p, t + 1]
            if self.hp['env_pi'] == 'calibrated':
                k = torch.multinomial(pi_all[p].cpu(), 1, generator=self._gen).squeeze(1)
                pi_in = self._sample_beliefs(k, n)
            else:
                pi_in = pi_all[p]
            mu, sig = self.net(x, pi_in, t.float() / S)
            loss = -_gauss_lp(y, mu, sig).mean()
            opt_phi.zero_grad()
            loss.backward()
            opt_phi.step()
            tot += loss.item()
        return tot / n_steps

    # ------------------------------------------------------------------- fit
    def fit(self, train: PathSet, val: PathSet = None, n_iters=60, n_id_steps=5, n_env_steps=50,
            val_every=10, val_id_steps=100, verbose=True):
        """
        Alternating training on `train` (no labels). Every `val_every` iterations, identify on
        `val` with phi frozen and keep the checkpoint with the best fitted log-lik per transition.
        Saves ckpt_best.pt, ckpt_last.pt, history.csv, training.png in out_dir.
        """
        if self.net is None:
            self.stats = self._stats_from(train)
            self.net = self._build_net()
        Xd, md = self._dev(train)
        P, L, n = Xd.shape
        S = L - 1
        self.theta_train = self._init_theta(P, n)
        opt_theta = torch.optim.Adam([self.theta_train], lr=self.hp['lr_theta'])
        opt_phi = torch.optim.Adam(self.net.parameters(), lr=self.hp['lr_phi'])
        best = -math.inf
        t_start = time.time()

        for it in range(n_iters):
            lam = self._lam(it / max(1, self.hp['lam_ramp_iters']))

            # ---- identity step: phi frozen, update every theta_r
            self._set_phi_trainable(False)
            self.net.eval()
            if n_id_steps == 0:                                        # theta fixed: log H only, J not computed
                with torch.no_grad():
                    pi0 = torch.softmax(self.theta_train, dim=1)
                    H = -(pi0 * torch.log(pi0 + 1e-12)).sum(dim=1) / math.log(n)
                    J = torch.full((P,), float('nan'), device=self.device)     # float32: MPS has no float64
            for _ in range(n_id_steps):
                opt_theta.zero_grad()
                J, H = self._identity_objective(Xd, self.theta_train, lam,
                                                self.hp['id_time_batch'], backward=True)
                opt_theta.step()

            # ---- env step: theta frozen, update phi
            self._set_phi_trainable(True)
            self.net.train()
            env_nll = self._env_steps(Xd, self.theta_train, n_env_steps, opt_phi)

            # ---- logging (labels used ONLY for the *_LOG diagnostics)
            with torch.no_grad():
                pi = torch.softmax(self.theta_train, dim=1)
                rec = {'iter': it, 'lam': lam, 'env_nll': env_nll,
                       'train_loglik_per_trans': J.mean().item() / (S * n),
                       'train_H': H.mean().item(),
                       'train_max_pi': pi.max(dim=1).values.mean().item(),
                       'train_acc_LOG': (pi.argmax(dim=1) == md).float().mean().item(),
                       'train_pi_true_LOG': pi[torch.arange(P, device=self.device), md].mean().item(),
                       'elapsed_sec': round(time.time() - t_start, 1)}

            # ---- validation: phi frozen, identity only, label-free selection
            if val is not None and ((it + 1) % val_every == 0 or it == n_iters - 1):
                pi_v, J_v, H_v = self.identify(val, n_steps=val_id_steps)
                Sv, nv = val.X.shape[2] - 1, val.X.shape[1]
                rec['val_loglik_per_trans'] = float(J_v.mean() / (Sv * nv))
                rec['val_max_pi'] = float(pi_v.max(axis=1).mean())
                rec['val_acc_LOG'] = float((pi_v.argmax(axis=1) == val.major).mean())
                if rec['val_loglik_per_trans'] > best:
                    best = rec['val_loglik_per_trans']
                    self.save(os.path.join(self.out_dir, 'ckpt_best.pt'))
                    rec['saved_best'] = 1

            self.history.append(rec)
            if verbose:
                msg = (f"  iter {it:3d}  lam {lam:6.1f}  env_nll {env_nll:.6f}  "
                       f"train: max_pi {rec['train_max_pi']:.3f}  H {rec['train_H']:.3f}  "
                       f"acc_LOG {rec['train_acc_LOG']:.2f}  pi_true_LOG {rec['train_pi_true_LOG']:.3f}")
                if 'val_loglik_per_trans' in rec:
                    msg += (f"  | val: loglik {rec['val_loglik_per_trans']:.6f}  "
                            f"acc_LOG {rec['val_acc_LOG']:.2f}{'  *' if rec.get('saved_best') else ''}")
                print(msg + f"  ({rec['elapsed_sec']:.0f}s)", flush=True)

        self.save(os.path.join(self.out_dir, 'ckpt_last.pt'))
        self._write_history()
        self.plot_training()
        return self

    # ------------------------------------------------------------------ test
    @torch.no_grad()
    def _loglik_fixed_pi(self, Xd, pi_fixed):
        """full-path log-lik per realization for a given pi (P, n)."""
        self.net.eval()
        P, L, n = Xd.shape
        S = L - 1
        tau = torch.arange(S, device=self.device, dtype=torch.float32) / S
        out = np.zeros(P)
        for p in range(P):
            mu, sig = self.net(Xd[p, :S], pi_fixed[p:p + 1].expand(S, n), tau)
            out[p] = _gauss_lp(Xd[p, 1:], mu, sig).double().sum().item()
        return out

    def test(self, test: PathSet, n_steps=150, tag='test'):
        """
        phi frozen; identify on `test` (no labels), then report against the ground truth.
        Writes {tag}_per_realization.csv, {tag}_summary.json, {tag}.png in out_dir.
        """
        pi, J, H = self.identify(test, n_steps=n_steps)
        Xd, md = self._dev(test)
        P, L, n = Xd.shape
        S = L - 1
        J_true = self._loglik_fixed_pi(Xd, F.one_hot(md, n).float())   # reference only

        rows = []
        for p in range(P):
            m = int(test.major[p])
            pred = int(pi[p].argmax())
            oracle_pred = int(np.argmax(oracle_enum_loglik(self.mfg, test.X[p])))
            rows.append({'seed': int(test.seeds[p]), 'true_idx': m, 'predicted_idx': pred,
                         'correct': int(pred == m), 'pi_true': float(pi[p, m]),
                         'rank_true': int(1 + (pi[p] > pi[p, m]).sum()),
                         'max_pi': float(pi[p].max()), 'entropy': float(H[p]),
                         'loglik_inferred_per_trans': float(J[p] / (S * n)),
                         'loglik_truelabel_per_trans': float(J_true[p] / (S * n)),
                         'oracle_enum_correct': int(oracle_pred == m)})

        summary = {'n': P,
                   'accuracy': float(np.mean([r['correct'] for r in rows])),
                   'mean_rank_true': float(np.mean([r['rank_true'] for r in rows])),
                   'median_pi_true': float(np.median([r['pi_true'] for r in rows])),
                   'mean_max_pi': float(np.mean([r['max_pi'] for r in rows])),
                   'oracle_enum_accuracy': float(np.mean([r['oracle_enum_correct'] for r in rows])),
                   'mean_loglik_gap_inferred_minus_truelabel_1e3':
                       float(1e3 * np.mean([r['loglik_inferred_per_trans'] - r['loglik_truelabel_per_trans']
                                            for r in rows]))}

        with open(os.path.join(self.out_dir, f'{tag}_per_realization.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        with open(os.path.join(self.out_dir, f'{tag}_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        idx = np.arange(P)
        ax[0].bar(idx - 0.2, [r['pi_true'] for r in rows], width=0.4, label='pi on true major')
        ax[0].bar(idx + 0.2, [r['max_pi'] for r in rows], width=0.4, label='max pi')
        for i, r in enumerate(rows):
            ax[0].text(i, 1.02, 'Y' if r['correct'] else 'N', ha='center', fontsize=8)
        ax[0].set_ylim(0, 1.1); ax[0].set_xlabel('test realization'); ax[0].legend()
        ax[0].set_title(f"{tag}: accuracy {summary['accuracy']:.2f}  (oracle {summary['oracle_enum_accuracy']:.2f})")
        gaps = [1e3 * (r['loglik_inferred_per_trans'] - r['loglik_truelabel_per_trans']) for r in rows]
        ax[1].bar(idx, gaps)
        ax[1].axhline(0, color='k', lw=0.8)
        ax[1].set_xlabel('test realization'); ax[1].set_ylabel('1e-3 nats / transition')
        ax[1].set_title('log-lik(inferred pi) - log-lik(true one-hot)')
        plt.tight_layout(); plt.savefig(os.path.join(self.out_dir, f'{tag}.png'), dpi=150); plt.close(fig)

        print(f"  {tag}: " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                        for k, v in summary.items()), flush=True)
        return summary, rows

    # ------------------------------------------------------ save / load / plots
    def save(self, path):
        torch.save({'state': self.net.state_dict(), 'stats': self.stats, 'hp': self.hp,
                    'history': self.history,
                    'theta_train': None if self.theta_train is None else self.theta_train.detach().cpu()},
                   path)

    @classmethod
    def load(cls, mfg, path, device=None, out_dir=None):
        ck = torch.load(path, map_location='cpu')
        est = cls(mfg, device=device, out_dir=out_dir or os.path.dirname(path) or '.', **ck['hp'])
        est.stats = ck['stats']
        est.net = est._build_net()
        est.net.load_state_dict(ck['state'])
        est.history = ck['history']
        if ck['theta_train'] is not None:
            est.theta_train = ck['theta_train'].to(est.device)
        return est

    def _write_history(self):
        if not self.history:
            return
        keys = sorted({k for r in self.history for k in r}, key=lambda k: (k != 'iter', k))
        with open(os.path.join(self.out_dir, 'history.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in self.history:
                w.writerow({k: r.get(k, '') for k in keys})

    def plot_training(self, path=None):
        h = self.history
        it = [r['iter'] for r in h]
        fig, ax = plt.subplots(2, 2, figsize=(12, 8))
        ax[0, 0].plot(it, [r['env_nll'] for r in h])
        ax[0, 0].set_title('env step NLL (train batches)')
        ax[0, 1].plot(it, [r['train_max_pi'] for r in h], label='mean max pi')
        ax[0, 1].plot(it, [r['train_H'] for r in h], label='mean entropy')
        ax[0, 1].plot(it, [r['train_pi_true_LOG'] for r in h], label='mean pi on true (LOG)')
        ax[0, 1].set_title('train identities'); ax[0, 1].legend()
        ax[1, 0].plot(it, [r['train_acc_LOG'] for r in h], label='train acc (LOG)')
        v = [r for r in h if 'val_acc_LOG' in r]
        if v:
            ax[1, 0].plot([r['iter'] for r in v], [r['val_acc_LOG'] for r in v], 'o-', label='val acc (LOG)')
            ax[1, 1].plot([r['iter'] for r in v], [r['val_loglik_per_trans'] for r in v], 'o-')
        ax[1, 0].set_title('accuracy (diagnostic only)'); ax[1, 0].set_ylim(-0.05, 1.05); ax[1, 0].legend()
        ax[1, 1].set_title('val fitted log-lik per transition (selection score)')
        for a in ax.flat:
            a.set_xlabel('iteration'); a.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(path or os.path.join(self.out_dir, 'training.png'), dpi=150)
        plt.close(fig)

