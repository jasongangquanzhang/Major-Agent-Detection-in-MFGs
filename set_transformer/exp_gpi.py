"""
exp_gpi.py -- PoolNet with the belief-weighted pooling channel g_pi = sum_j pi_j W_pi h_j.
Training and identify settings are exactly those of baseline.py; only pi_pool=True changes.

    python exp_gpi.py [--force]

Rows appended to results.csv (all on test, labels only inside eval.py):
    gpi_lam*                   identify from uniform (the main question)
    gpi_A_initonly             top-1 of the full-path gradient at uniform (old model: 0.12)
    gpi_B_infl_t0.01_lam*      influence start with max pi0 = 0.01 (old model: 0.76 / 0.88)
"""

import argparse
import os
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from baseline import (BATCH, DEVICE, EPS, FLOOR, ID_LR, ID_SEED, ID_STEPS, LR, N_STEPS, SEED,
                      THETA_NOISE, TIME_BATCH)
from bench_data import load_config, load_split, load_train_major, to_pathdata
from estimator import Estimator, noisy_beliefs
from eval import append_results, evaluate
from init_a import grad_at_uniform, scale_to_target, softmax_rows
from init_b import influence_score

LAMS = [0.0, 10.0]
B_TARGET = 0.01
OUT, RUNS, PREDS = 'results.csv', 'runs', 'preds'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    cfg = load_config()
    ckpt = f'{RUNS}/gpi_eps0_seed{SEED}.pt'

    if os.path.exists(ckpt) and not a.force:
        print('load', ckpt)
        est = Estimator.load(ckpt, device=DEVICE)
    else:
        Xtr, seeds_tr = load_split('train')
        major = torch.as_tensor(load_train_major(seeds_tr))
        train = to_pathdata(Xtr, F.one_hot(major, Xtr.shape[1]).float().numpy(), device=DEVICE)
        est = Estimator.init_from_train(train, cfg['dt'], device=DEVICE, seed=SEED, pi_pool=True)
        print('parameters:', sum(p.numel() for p in est.net.parameters()))
        t0 = time.time()
        est.train(train, n_steps=N_STEPS, batch_size=BATCH, lr=LR,
                  belief=partial(noisy_beliefs, eps=EPS, floor=FLOOR), eval_every=1000)
        print(f'train: {time.time() - t0:.0f}s')
        est.save(ckpt)

    Xs, seeds = load_split('test')
    P, n, _ = Xs.shape
    data = to_pathdata(Xs, np.full((P, n), 1.0 / n), device=DEVICE)
    nll_unif = est.nll(data)
    print(f'test NLL with uniform pi (no identify): {nll_unif:.6f}')

    def record(tag, pi, **extra):
        pf = f'{PREDS}/{tag}.npz'
        np.savez(pf, pi=pi, seeds=seeds)
        res = evaluate(pi, est=est, seeds=seeds)
        append_results({'tag': tag, 'time': time.strftime('%Y-%m-%d %H:%M'), **res, 'pi_file': pf,
                        'ckpt': ckpt, 'test_nll_uniform_pi': nll_unif, **extra}, OUT)
        print(f"{tag:24s} acc {res['accuracy']:.3f}  rank med {res['median_rank_true']:.0f} "
              f"mean {res['mean_rank_true']:.1f}  test_nll {res['test_nll']:.6f}  "
              f"entropy_norm {res['entropy_norm']:.3f}", flush=True)

    def run(tag, lam, th0, **extra):
        est.gen.manual_seed(ID_SEED)
        t = time.time()
        pi = est.identify(data.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR, theta_noise=THETA_NOISE,
                          time_batch=TIME_BATCH, theta0=th0, optimizer='adam')
        record(tag, pi, lam=lam, optimizer='adam', identify_sec=round(time.time() - t, 1), **extra)

    # 1. from uniform
    for lam in LAMS:
        run(f'gpi_lam{lam:g}', lam, None, init='uniform')

    # 2. is the gradient at uniform informative now?
    G = grad_at_uniform(est, data.X)
    Z = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True)
    record('gpi_A_initonly', softmax_rows(np.stack([scale_to_target(Z[r], 0.03) * Z[r] for r in range(P)])),
           init='grad', init_target=0.03)

    # 3. weak influence start
    S = np.stack([influence_score(Xs[r], cfg['dt']) for r in range(P)])
    Zb = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    th0 = np.stack([scale_to_target(Zb[r], B_TARGET) * Zb[r] for r in range(P)])
    for lam in LAMS:
        run(f'gpi_B_infl_t{B_TARGET:g}_lam{lam:g}', lam, th0, init='influence', init_target=B_TARGET)


if __name__ == '__main__':
    main()
