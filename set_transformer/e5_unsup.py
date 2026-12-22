"""
e5_unsup.py -- unsupervised alternating training of f (PoolNet + g_pi) and the train beliefs.
No labels enter any gradient or any model choice. Train labels are read ONLY for the *_LOG columns.

    python e5_unsup.py [--K 60 --n_id 5 --n_env 100 --lam 0 --seed 0 --tag unsup_gpi]
    -> runs/<tag>_seed<s>.pt, _history.csv (incl. PMA attention stats), _theta.npz, _pma_seeds.npy;  results/main.csv rows <tag>_seed<s>_lam*

The method is Estimator.fit_unsupervised (estimator.py): f = PoolNet(pi_pool=True), one theta_r
per train path from near-uniform, K rounds of pi_step (n_id) then f_step (n_env).
This script only sets it up, logs (train labels -> *_LOG columns, via the callback), saves,
and scores on test: env fit, identify from uniform.
Result (2026-12-07, seed 0): train acc_LOG 0.01 -> 1.00 by iter 35; test acc 0.98 / 0.98,
gain 0.386e-3 (supervised 0.432).
"""

import argparse
import csv
import math
import os
import time

import numpy as np

from data import DATASET, DT, load, load_train_major
from estimator import Estimator, PathData
from eval import env_fit
from experiment import (BATCH, DEVICE, FLOOR, ID_LR, LAMS, LR, RUNS, THETA_NOISE, TIME_BATCH,
                        identify_and_score, pma_stats, test_set)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=60)
    ap.add_argument('--n_id', type=int, default=5)
    ap.add_argument('--n_env', type=int, default=100)
    ap.add_argument('--lam', type=float, default=0.0, help='entropy weight in the identity step')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='unsup_gpi')
    ap.add_argument('--n_seeds', type=int, default=2, help='PMA seeds of PoolNet')
    ap.add_argument('--arch', default='pool', choices=['pool', 'lin'],
                    help='pool: PoolNet + g_pi;  lin: LinearNet (linear in the states)')
    ap.add_argument('--linear', action='store_true', help='PoolNet with every GELU -> identity')
    ap.add_argument('--d', type=int, default=32, help='width of the agent embedding')
    ap.add_argument('--hidden', type=int, default=64, help='width of the MLP hidden layers')
    ap.add_argument('--no_gpi', action='store_true', help='ablation: PoolNet without the g_pi channel')
    a = ap.parse_args()
    run = f'{RUNS}/{a.tag}_seed{a.seed}'
    os.makedirs(RUNS, exist_ok=True)

    Xtr, seeds_tr = load('train')
    X = PathData.from_numpy(Xtr, device=DEVICE).X                        # (P, L, n) time-major
    P, _, n = X.shape
    est = Estimator.init_from_train(X, DT, device=DEVICE, seed=a.seed, pi_pool=not a.no_gpi,
                                    n_seeds=a.n_seeds, arch=a.arch, linear=a.linear, d=a.d, hidden=a.hidden)
    has_pma = hasattr(est.net, 'seeds')                                  # LinearNet has no PMA

    major_LOG = load_train_major()                                       # logging only
    hist, seeds_hist, t0 = [], [], time.time()

    def log(k, pi, nll):                                                 # labels only here, never in a gradient
        p = pi.cpu().numpy()
        p_true = p[np.arange(P), major_LOG]
        H = -(p * np.log(np.clip(p, 1e-300, None))).sum(1) / math.log(n)
        rec = {'iter': k, 'phi_steps': k * a.n_env, 'train_nll': nll,
               'max_pi_mean': float(p.max(1).mean()), 'entropy_norm_mean': float(H.mean()),
               'acc_LOG': float((p.argmax(1) == major_LOG).mean()),
               'pi_true_mean_LOG': float(p_true.mean()),
               'pi_true_over_uniform_LOG': float(p_true.mean() * n),
               **(pma_stats(est.net, X, pi, major_LOG) if has_pma else {}),  # what the PMA seeds attend to
               'sec': round(time.time() - t0, 1)}
        hist.append(rec)
        if has_pma:
            seeds_hist.append(est.net.seeds.detach().cpu().numpy())      # raw seed vectors (S, d)
        if k % 5 == 0 or k == 1:
            print(f"iter {k:3d}  train_nll {nll:.6f}  max_pi {rec['max_pi_mean']:.4f}  "
                  f"H {rec['entropy_norm_mean']:.3f}  | LOG acc {rec['acc_LOG']:.2f}  "
                  f"pi_true x n {rec['pi_true_over_uniform_LOG']:.2f}"
                  + (("  | att H " + '/'.join(f"{rec[f'att_H{s}']:.3f}" for s in range(a.n_seeds))
                      + "  top " + '/'.join(f"{rec[f'att_top{s}']:.3f}" for s in range(a.n_seeds)))
                     if has_pma else '')
                  + f"  ({rec['sec']:.0f}s)", flush=True)

    theta = est.fit_unsupervised(X, a.K, a.n_id, a.n_env, lam=a.lam, batch_size=BATCH, lr=LR,
                                 id_lr=ID_LR, theta_noise=THETA_NOISE, time_batch=TIME_BATCH,
                                 floor=FLOOR, callback=log)

    with open(f'{run}_history.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    est.save(f'{run}.pt')
    if has_pma:
        np.save(f'{run}_pma_seeds.npy', np.stack(seeds_hist))           # (K, S, d)
    np.savez(f'{run}_theta.npz', theta=theta.cpu().numpy(), seeds=seeds_tr)

    fit = env_fit(est)
    print(f"env fit on test: gain {fit['gain_1e3']:.3f}e-3", flush=True)
    test, seeds = test_set()
    for lam in LAMS:
        identify_and_score(est, test, seeds, f'{a.tag}_seed{a.seed}_lam{lam:g}', 'results/main.csv',
                           lam, ckpt=f'{run}.pt', **fit,
                           train=f'unsupervised K={a.K} n_id={a.n_id} n_env={a.n_env} lam_id={a.lam} '
                                 f'arch={a.arch} linear={a.linear} n_seeds={a.n_seeds} d={a.d} hidden={a.hidden} '
                                 f'g_pi={not a.no_gpi} data={DATASET}',
                           train_acc_LOG=hist[-1]['acc_LOG'])


if __name__ == '__main__':
    main()
