"""
check_mps.py -- precision and speed of MPS float32 vs CPU float64 (reference) and CPU float32.

    python check_mps.py [--ckpt result_noisy/eps0_seed0.pt]

Same weights everywhere (copied from one checkpoint). On the val paths of data/:
  1. log-lik J per path (sum over all transitions and agents) with uniform pi and with a
     spike on agent 0 (label-free; any fixed pi works for a precision check)
  2. gradient dJ/dtheta at theta = 0 (where identify starts): max abs diff, rank agreement
  3. speed: Estimator.train steps/s (B=256) and identify steps/s (20 val paths, time_batch=128)
No labels are read. Training-speed runs use random fake majors (speed does not depend on them).
"""

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from bench_data import load_split, load_config
from estimator import Estimator, PathData, gauss_lp, noisy_beliefs
from functools import partial

CONFIGS = [('cpu', torch.float64), ('cpu', torch.float32), ('mps', torch.float32)]


def path_J(net, X, pi, dev, dtype):
    """X (P, L, n) time-major numpy, pi (P, n) -> J (P,) total log-lik per path, float64 numpy."""
    P, L, n = X.shape
    S = L - 1
    tau = torch.arange(S, dtype=dtype, device=dev) / S
    out = np.zeros(P)
    with torch.no_grad():
        for r in range(P):
            x = torch.as_tensor(X[r], dtype=dtype, device=dev)
            p = torch.as_tensor(pi[r], dtype=dtype, device=dev)
            mu, sig = net(x[:S], p.expand(S, n), tau)
            out[r] = float(gauss_lp(x[1:], mu, sig).sum().item())
    return out


def grad_at_uniform(net, X, dev, dtype):
    """dJ/dtheta at theta = 0 for every path, full path (no time subsampling) -> (P, n)."""
    P, L, n = X.shape
    S = L - 1
    tau = torch.arange(S, dtype=dtype, device=dev) / S
    G = np.zeros((P, n))
    for r in range(P):
        x = torch.as_tensor(X[r], dtype=dtype, device=dev)
        theta = torch.zeros(n, dtype=dtype, device=dev, requires_grad=True)
        pi = torch.softmax(theta, 0)
        mu, sig = net(x[:S], pi.expand(S, n), tau)
        gauss_lp(x[1:], mu, sig).sum().backward()
        G[r] = theta.grad.cpu().numpy().astype(np.float64)
    return G


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def sync(dev):
    if dev == 'mps':
        torch.mps.synchronize()


def train_speed(dev, Xtr, stats, n_steps, dtype):
    """steps/s of Estimator.train with the real belief transform; fake majors."""
    P, L, n = Xtr.shape
    fake = torch.randint(n, (P,), generator=torch.Generator().manual_seed(0))
    pi = torch.nn.functional.one_hot(fake, n).to(dtype)
    data = PathData(torch.as_tensor(Xtr, dtype=dtype, device=dev), pi.to(dev), None)
    est = Estimator(stats, device=dev, seed=0)
    est.net.to(dtype)
    belief = partial(noisy_beliefs, eps=0.0, floor=(0.01, 1.0))
    if dtype == torch.float64:
        belief_d = lambda p, g: belief(p, g).double()
    else:
        belief_d = belief
    est.train(data, n_steps=5, belief=belief_d, eval_every=10 ** 9, verbose=False)   # warm-up
    sync(dev)
    t0 = time.time()
    est.train(data, n_steps=n_steps, belief=belief_d, eval_every=10 ** 9, verbose=False)
    sync(dev)
    return n_steps / (time.time() - t0)


def identify_speed(est_src, dev, dtype, Xv, n_steps):
    est = copy.deepcopy(est_src)
    est.device = torch.device(dev)
    est.net.to(dev).to(dtype)
    X = torch.as_tensor(Xv, dtype=dtype, device=dev)
    if dtype == torch.float64:
        est.identify(X[:2], n_steps=1)
    est.identify(X, n_steps=2)                                   # warm-up
    sync(dev)
    t0 = time.time()
    est.identify(X, n_steps=n_steps)
    sync(dev)
    return n_steps / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='result_noisy/eps0_seed0.pt')
    ap.add_argument('--train_steps', type=int, default=200)
    ap.add_argument('--id_steps', type=int, default=10)
    ap.add_argument('--out', default='check_mps.json')
    a = ap.parse_args()

    Xv, _ = load_split('val')
    Xv = np.ascontiguousarray(Xv.transpose(0, 2, 1))             # (P, L, n) time-major, float64
    P, L, n = Xv.shape
    pis = {'uniform': np.full((P, n), 1.0 / n)}
    spike = np.full((P, n), 0.001 / (n - 1)); spike[:, 0] = 0.999
    pis['spike_on_agent0'] = spike

    src = Estimator.load(a.ckpt, device='cpu')
    J, Gr = {}, {}
    for dev, dt in CONFIGS:
        net = copy.deepcopy(src.net).to(dev).to(dt).eval()
        key = f'{dev}_{str(dt).split(".")[-1]}'
        t0 = time.time()
        J[key] = {k: path_J(net, Xv, p, dev, dt) for k, p in pis.items()}
        Gr[key] = grad_at_uniform(net, Xv, dev, dt)
        print(f'  {key}: J and grad in {time.time() - t0:.1f}s', flush=True)

    ref = 'cpu_float64'
    per = (L - 1) * n
    rep = {'n_paths': P, 'transitions_per_path': per, 'loglik': {}, 'grad_at_uniform': {}, 'speed': {}}
    for key in J:
        if key == ref:
            continue
        for k in pis:
            d = J[key][k] - J[ref][k]
            rep['loglik'][f'{key}/{k}'] = {
                'max_abs_dJ_path_nats': float(np.abs(d).max()),
                'mean_abs_dJ_path_nats': float(np.abs(d).mean()),
                'max_abs_dNLL_per_transition': float(np.abs(d).max() / per),
                'J_ref_path_mean': float(J[ref][k].mean())}
        dJs = (J[key]['spike_on_agent0'] - J[key]['uniform']) - (J[ref]['spike_on_agent0'] - J[ref]['uniform'])
        rep['loglik'][f'{key}/spike_minus_uniform'] = {'max_abs_diff_nats': float(np.abs(dJs).max())}
        g, g0 = Gr[key], Gr[ref]
        top1 = np.mean([g[r].argmax() == g0[r].argmax() for r in range(P)])
        top10 = np.mean([len(set(np.argsort(-g[r])[:10]) & set(np.argsort(-g0[r])[:10])) / 10 for r in range(P)])
        rep['grad_at_uniform'][key] = {
            'max_abs_diff': float(np.abs(g - g0).max()),
            'ref_grad_abs_median': float(np.median(np.abs(g0))),
            'rel_err_max': float(np.abs(g - g0).max() / np.abs(g0).max()),
            'spearman_min': min(spearman(g[r], g0[r]) for r in range(P)),
            'top1_agree': float(top1), 'top10_overlap': float(top10)}

    cfg = load_config()
    Xtr, _ = load_split('train')
    Xtr = np.ascontiguousarray(Xtr.transpose(0, 2, 1))
    stats = src.cfg['stats']
    for dev, dt in CONFIGS:
        key = f'{dev}_{str(dt).split(".")[-1]}'
        tr = train_speed(dev, Xtr, stats, a.train_steps, dt)
        idf = identify_speed(src, dev, dt, Xv, a.id_steps)
        rep['speed'][key] = {'train_steps_per_s': tr, 'train_6000_steps_min': 6000 / tr / 60,
                             'identify_steps_per_s': idf, 'identify_150_steps_s': 150 / idf}
        print(f'  {key}: train {tr:.1f} it/s, identify {idf:.2f} it/s', flush=True)

    with open(a.out, 'w') as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
