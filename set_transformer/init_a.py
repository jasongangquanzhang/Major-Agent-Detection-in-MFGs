"""
init_a.py -- initialization A: start identify from the network's own full-path gradient, and/or
replace Adam by L-inf normalized GD. Same f (runs/baseline_eps0_seed0.pt), same test paths, same
identify settings and seed as baseline.py; only theta0 and the optimizer change. No labels here.

    python init_a.py

theta0 (label-free, per path):
    g = dJ/dtheta at theta = 0, J over ALL S transitions (no subsampling)
    z = (g - mean g) / std g
    theta0 = c * z,  c chosen by bisection so that max_j softmax(c z)_j = TARGET
Rows appended to results.csv:
    baseline_rerun_lam*        defaults again: checks that the identify edit changed nothing
    A_initonly_t*              pi0 = softmax(theta0) scored directly, no GD
    A1_grad_adam_t*_lam*       grad start + Adam
    A2_unif_ngd_lam*           uniform start + normalized GD
    A3_grad_ngd_t*_lam*        grad start + normalized GD
"""

import math
import time

import numpy as np
import torch

from baseline import DEVICE, ID_LR, ID_SEED, ID_STEPS, THETA_NOISE, TIME_BATCH
from bench_data import load_split, to_pathdata
from estimator import Estimator, gauss_lp
from eval import append_results, evaluate

CKPT = 'runs/baseline_eps0_seed0.pt'
LAMS = [0.0, 10.0]
TARGETS = [0.01, 0.03, 0.1]
NGD_TARGET = 0.03                     # grad start used together with normalized GD
OUT, PREDS = 'results.csv', 'preds'


def grad_at_uniform(est, X):
    """dJ/dtheta at theta = 0 per path, full path. X (P, L, n) time-major tensor -> (P, n) numpy."""
    P, L, n = X.shape
    S = L - 1
    tau = torch.arange(S, device=est.device, dtype=torch.float32) / S
    est.net.eval()
    G = np.zeros((P, n))
    for r in range(P):
        theta = torch.zeros(n, device=est.device, requires_grad=True)
        pi = torch.softmax(theta, 0)
        mu, sig = est.net(X[r, :S], pi.expand(S, n), tau)
        gauss_lp(X[r, 1:], mu, sig).sum().backward()
        G[r] = theta.grad.cpu().numpy().astype(np.float64)
    est.net.zero_grad(set_to_none=True)
    return G


def scale_to_target(z, target):
    """c >= 0 with max softmax(c z) = target (bisection on c, per path)."""
    def top(c):
        e = np.exp(c * z - (c * z).max())
        return e.max() / e.sum()
    lo, hi = 0.0, 1.0
    while top(hi) < target:
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if top(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def softmax_rows(a):
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    est = Estimator.load(CKPT, device=DEVICE)
    Xs, seeds = load_split('test')
    P, n, _ = Xs.shape
    data = to_pathdata(Xs, np.full((P, n), 1.0 / n), device=DEVICE)

    t0 = time.time()
    G = grad_at_uniform(est, data.X)
    Z = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True)
    print(f'full-path gradient at uniform: {time.time() - t0:.0f}s', flush=True)
    theta0 = {t: np.stack([scale_to_target(Z[r], t) * Z[r] for r in range(P)]) for t in TARGETS}
    np.savez(f'{PREDS}/A_grad_at_uniform.npz', G=G, seeds=seeds)

    def record(tag, pi, **extra):
        pf = f'{PREDS}/{tag}.npz'
        np.savez(pf, pi=pi, seeds=seeds)
        res = evaluate(pi, est=est, seeds=seeds)
        append_results({'tag': tag, 'time': time.strftime('%Y-%m-%d %H:%M'), **res,
                        'pi_file': pf, 'ckpt': CKPT, **extra}, OUT)
        print(f"{tag:28s} acc {res['accuracy']:.3f}  test_nll {res['test_nll']:.6f}  "
              f"entropy_norm {res['entropy_norm']:.3f}", flush=True)

    def run(tag, lam, th0, optimizer, **extra):
        est.gen.manual_seed(ID_SEED)
        t = time.time()
        pi = est.identify(data.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR, theta_noise=THETA_NOISE,
                          time_batch=TIME_BATCH, theta0=th0, optimizer=optimizer)
        record(tag, pi, lam=lam, optimizer=optimizer, identify_sec=round(time.time() - t, 1), **extra)

    for lam in LAMS:
        run(f'baseline_rerun_lam{lam:g}', lam, None, 'adam', init='uniform')
    for t in TARGETS:
        record(f'A_initonly_t{t:g}', softmax_rows(theta0[t]), init='grad', init_target=t)
    for t in TARGETS:
        for lam in LAMS:
            run(f'A1_grad_adam_t{t:g}_lam{lam:g}', lam, theta0[t], 'adam', init='grad', init_target=t)
    for lam in LAMS:
        run(f'A2_unif_ngd_lam{lam:g}', lam, None, 'ngd', init='uniform')
    for lam in LAMS:
        run(f'A3_grad_ngd_t{NGD_TARGET:g}_lam{lam:g}', lam, theta0[NGD_TARGET], 'ngd',
            init='grad', init_target=NGD_TARGET)


if __name__ == '__main__':
    main()
