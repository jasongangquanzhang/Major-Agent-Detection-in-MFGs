"""
estimator.py -- a small wrapper around PoolNet with three jobs.

    est = Estimator.from_train(train, dt)       # 1. build (scale constants from train.X)
    est = Estimator.load(path)                   #    ... or load saved weights
    est.train(train, val=None, belief=...)       # 2. fit f on the GIVEN beliefs pi (val: monitoring only)
    res = est.test(test)                         # 3. measure: environment fit + finding the major

Data and beliefs always come from outside (PathData). The estimator only holds the network.
Nothing here uses the true model / oracle. True majors are used only inside test() for scoring.
"""

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from model import PoolNet, HALF_LOG_2PI
from utility import PathSet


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
    major : (Nsim,)      true major index, or None. Used ONLY by test() for scoring.
    """
    X: torch.Tensor
    pi: torch.Tensor
    major: torch.Tensor = None

    @classmethod
    def from_pathset(cls, ps: PathSet, pi='onehot', device='cpu'):
        """pi: 'onehot' (on the true major), 'uniform', or an array of shape (Nsim, n)."""
        X = torch.as_tensor(np.ascontiguousarray(ps.X.transpose(0, 2, 1)),
                            dtype=torch.float32, device=device)
        Nsim, Ndt, n = X.shape
        major = torch.as_tensor(ps.major, dtype=torch.long, device=device)
        if isinstance(pi, str): 
            if pi == 'onehot':
                pi = F.one_hot(major, n).float()
            elif pi == 'uniform':
                pi = torch.full((Nsim, n), 1.0 / n, device=device)
            else:
                raise ValueError(f"unknown pi '{pi}'")
        pi = torch.as_tensor(pi, dtype=torch.float32, device=device) # Only for test
        assert pi.shape == (Nsim, n)
        return cls(X, pi, major)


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

    # ------------------------------------------------------------- 1. build / load
    def __init__(self, stats, d=32, hidden=64, n_seeds=2, device='cpu', seed=0, pi_pool=False):
        self.cfg = dict(stats=stats, d=d, hidden=hidden, n_seeds=n_seeds, seed=seed, pi_pool=pi_pool)
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.net = PoolNet(stats, d=d, n_seeds=n_seeds, hidden=hidden, pi_pool=pi_pool).to(self.device)
        self.gen = torch.Generator().manual_seed(seed)              # all sampling (CPU generator)
        self.history = []

    @classmethod
    def init_from_train(cls, train: PathData, dt, **kw):
        """New model whose scale constants come from the training paths."""
        return cls(compute_stats(train.X, dt), **kw)

    def save(self, path):
        torch.save({'cfg': self.cfg, 'state': self.net.state_dict(), 'history': self.history}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location='cpu')
        est = cls(**ck['cfg'], device=device)
        est.net.load_state_dict(ck['state'])
        est.history = ck['history']
        return est

    # ------------------------------------------------------------------- 2. train
    def train(self, train: PathData, val: PathData = None, n_steps=6000, batch_size=256, lr=1e-3,
              belief=None, eval_every=500, verbose=True):
        """
        Maximum likelihood on one-step transitions with the GIVEN beliefs. Keeps the LAST weights.
          each step: sample B pairs (r, t) from train; input (X[r,t], pi_in, t/S); target X[r,t+1]
                     pi_in = train.pi[r]                   if belief is None
                           = belief(train.pi[r], self.gen) otherwise (e.g. calibrated_beliefs)
          every eval_every steps: record train NLL, and val NLL with val.pi if val is given.
          val is for monitoring only: it never selects or restores weights.
        train_nll is measured on the transformed inputs, so it is not directly comparable to val_nll.
        """
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        Nsim, Ndt, n = train.X.shape
        S = Ndt - 1
        run, n_run, t0 = 0.0, 0, time.time()
        for step in range(1, n_steps + 1):
            self.net.train()
            r = torch.randint(Nsim, (batch_size,), generator=self.gen).to(self.device) # randomly sample realizations
            t = torch.randint(S, (batch_size,), generator=self.gen).to(self.device) # randomly sample time steps
            pi_in = train.pi[r] if belief is None else belief(train.pi[r], self.gen) ## TODO
            mu, sig = self.net(train.X[r, t], pi_in, t.float() / S)
            loss = -gauss_lp(train.X[r, t + 1], mu, sig).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item()
            n_run += 1

            if step % eval_every == 0 or step == n_steps:
                rec = {'step': step, 'train_nll': run / n_run}
                if val is not None:
                    rec['val_nll'] = self.nll(val)
                rec['sec'] = round(time.time() - t0, 1)
                run, n_run = 0.0, 0
                self.history.append(rec)
                if verbose:
                    vs = f"  val_nll {rec['val_nll']:.6f}" if 'val_nll' in rec else ""
                    print(f"  step {step:6d}  train_nll {rec['train_nll']:.6f}{vs}  ({rec['sec']:.0f}s)", flush=True)
        return self.history

    # -------------------------------------------------------------------- 3. test
    def test(self, test: PathData, spike=0.999, id_steps=150, lam=110.0, id_lr=0.05, verbose=True):
        """
        Model fixed. Two measurements on the test paths:
          environment : NLL per transition per agent with the near-one-hot truth
                        (pi_major = spike, others (1-spike)/(n-1); never exactly 1, as in training),
                        and with uniform pi
          finding     : identify() from uniform pi (no labels), then scored against test.major
        test.pi is not used.
        """
        assert test.major is not None, "test() needs test.major for scoring"
        Nsim, Ndt, n = test.X.shape
        pi_spike = torch.full((Nsim, n), (1.0 - spike) / (n - 1), device=self.device)
        pi_spike[torch.arange(Nsim, device=self.device), test.major.to(self.device)] = spike
        nll_spike = self.nll(test, pi=pi_spike)
        nll_unif = self.nll(test, pi=torch.full((Nsim, n), 1.0 / n, device=self.device))
        
        pi_hat = self.identify(test.X, n_steps=id_steps, lam=lam, lr=id_lr)
        major = test.major.cpu().numpy()
        p_true = pi_hat[np.arange(Nsim), major]
        rank = np.array([1 + (pi_hat[r] > p_true[r]).sum() for r in range(Nsim)])
        res = {'nll_spike_pi': nll_spike,
               'nll_uniform_pi': nll_unif,
               'gain_spike_vs_uniform_1e3': 1e3 * (nll_unif - nll_spike),
               'accuracy': float((pi_hat.argmax(1) == major).mean()),
               'mean_pi_true': float(p_true.mean()),
               'median_pi_true': float(np.median(p_true)),
               'mean_rank_true': float(rank.mean()),
               'pi_hat': pi_hat}
        if verbose:
            print("  test: " + "  ".join(f"{k} {v:.4f}" for k, v in res.items() if k != 'pi_hat'), flush=True)
        return res

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def nll(self, data: PathData, pi=None, per_path=False):
        """
        Average negative log-lik per transition per agent, over all paths and all time steps,
        with beliefs `pi` (Nsim, n) (default: data.pi). per_path=True returns a (Nsim,) numpy array instead.
        """
        self.net.eval()
        pi = data.pi if pi is None else pi
        Nsim, Ndt, n = data.X.shape
        S = Ndt - 1
        tau = torch.arange(S, device=self.device, dtype=torch.float32) / S
        out = np.zeros(Nsim)
        for r in range(Nsim):
            mu, sig = self.net(data.X[r, :S], pi[r:r + 1].expand(S, n), tau)
            out[r] = -gauss_lp(data.X[r, 1:], mu, sig).mean().item()
        return out if per_path else float(out.mean())

    def identify(self, X, n_steps=150, lam=110.0, lr=0.05, theta_noise=0.01,
                 time_batch=128, chunk=4, theta0=None, optimizer='adam'):
        """
        Model frozen. For every path find pi = softmax(theta) by gradient steps on theta:
            maximize  J_r(pi_r) - lam_s * H(pi_r) / log n
            J_r   = (S/Tp) * sum over Tp random time steps and all agents of log N(x_{t+1}; mu, sig^2)
            lam_s = lam * min(1, s / (n_steps/2))        (entropy weight ramps up over the first half)
        X: (Nsim, Ndt, n). Returns pi (Nsim, n) as numpy.
        theta0    : (Nsim, n) starting logits added to the noise, or None (= near uniform start)
        optimizer : 'adam'  Adam(lr)
                    'ngd'   theta -= lr * grad / max_j |grad_j|   per path (L-inf normalized GD:
                            the steepest agent moves lr, the others in proportion to their gradient)
        The noise draw and the time subsamples use self.gen identically for every theta0 / optimizer.
        TODO(open question): uniform time subsampling may be noisy if the signal sits near terminal time.
        """
        assert optimizer in ('adam', 'ngd'), optimizer
        Nsim, Ndt, n = X.shape
        S = Ndt - 1
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()
        theta = (torch.randn(Nsim, n, generator=self.gen) * theta_noise).to(self.device)
        if theta0 is not None:
            theta = theta + torch.as_tensor(theta0, dtype=theta.dtype, device=self.device)
        theta.requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=lr) if optimizer == 'adam' else None
        log_n = math.log(n)
        try:
            for s in range(n_steps):
                lam_s = lam * min(1.0, s / max(1, n_steps // 2))
                Tp = S if time_batch is None else min(time_batch, S) # how many time steps to subsample for each path
                tidx = torch.randperm(S, generator=self.gen)[:Tp].to(self.device) # randomly select Tp time steps for each path
                tau = tidx.float() / S
                theta.grad = None
                for r0 in range(0, Nsim, chunk):                       # chunks only to save memory
                    r1 = min(r0 + chunk, Nsim)
                    c = r1 - r0   # chunk (aka batch) size, one iteration runs for c realizations
                    pi = torch.softmax(theta[r0:r1], dim=1)          # (c, n)
                    x, y = X[r0:r1][:, tidx], X[r0:r1][:, tidx + 1]  # (c, Tp, n)
                    mu, sig = self.net(x.reshape(c * Tp, n),
                                       pi[:, None, :].expand(c, Tp, n).reshape(c * Tp, n),
                                       tau.repeat(c))
                    J = gauss_lp(y.reshape(c * Tp, n), mu, sig).view(c, Tp * n).sum(1) * (S / Tp)
                    H = -(pi * torch.log(pi + 1e-12)).sum(1) / log_n
                    (-(J - lam_s * H).sum()).backward()
                if opt is not None:
                    opt.step()
                else:
                    with torch.no_grad():
                        g = theta.grad
                        theta -= lr * g / g.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
        finally:
            for p in self.net.parameters():
                p.requires_grad_(True)
        return torch.softmax(theta.detach(), dim=1).cpu().numpy()
