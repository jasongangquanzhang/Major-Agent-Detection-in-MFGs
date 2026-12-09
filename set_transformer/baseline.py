"""
baseline.py -- the reference run on the fixed benchmark (existing setup, uniform start).

    python baseline.py [--force]

1. train f (PoolNet) on data/train.npz, supervised through calibrated beliefs:
   noisy_beliefs(eps=0, floor=(0.01, 1)), 6000 steps, B=256, lr 1e-3, seed 0, last weights kept
   (same as dec_1.ipynb). Train majors come from labels/train_major.npz only.
2. identify on data/test.npz from (near) uniform pi: theta ~ 0.01 N(0, I), 150 Adam steps,
   lr 0.05, time_batch 128, lambda ramp; lambda in LAMS. Same identify seed for every lambda.
3. eval.evaluate -> results.csv (one row per lambda).
"""

import argparse
import os
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from bench_data import load_config, load_split, load_train_major, to_pathdata
from estimator import Estimator, PathData, noisy_beliefs
from eval import append_results, evaluate

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
SEED, ID_SEED = 0, 1234
N_STEPS, BATCH, LR = 6000, 256, 1e-3
EPS, FLOOR = 0.0, (0.01, 1.0)
LAMS = [0.0, 10.0]
ID_STEPS, ID_LR, THETA_NOISE, TIME_BATCH = 150, 0.05, 0.01, 128
RUNS, PREDS = 'runs', 'preds'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true', help='retrain even if the checkpoint exists')
    ap.add_argument('--out', default='results.csv')
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(PREDS, exist_ok=True)
    cfg = load_config()
    ckpt = f'{RUNS}/baseline_eps0_seed{SEED}.pt'

    # ---- 1. train
    if os.path.exists(ckpt) and not a.force:
        print('load', ckpt)
        est = Estimator.load(ckpt, device=DEVICE)
    else:
        Xtr, seeds_tr = load_split('train')
        major = torch.as_tensor(load_train_major(seeds_tr))
        n = Xtr.shape[1]
        train = to_pathdata(Xtr, F.one_hot(major, n).float().numpy(), device=DEVICE)
        est = Estimator.init_from_train(train, cfg['dt'], device=DEVICE, seed=SEED)
        t0 = time.time()
        est.train(train, n_steps=N_STEPS, batch_size=BATCH, lr=LR,
                  belief=partial(noisy_beliefs, eps=EPS, floor=FLOOR), eval_every=1000)
        print(f'train: {time.time() - t0:.0f}s')
        est.save(ckpt)

    # ---- 2. identify on test from uniform, 3. evaluate
    Xs, seeds_s = load_split('test')
    P, n, _ = Xs.shape
    data = to_pathdata(Xs, np.full((P, n), 1.0 / n), device=DEVICE)
    nll_unif = est.nll(data)
    print(f'test NLL with uniform pi (no identify): {nll_unif:.6f}')
    for lam in LAMS:
        est.gen.manual_seed(ID_SEED)
        t0 = time.time()
        pi = est.identify(data.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR,
                          theta_noise=THETA_NOISE, time_batch=TIME_BATCH)
        sec = time.time() - t0
        pf = f'{PREDS}/baseline_eps0_seed{SEED}_lam{lam:g}.npz'
        np.savez(pf, pi=pi, seeds=seeds_s)
        res = evaluate(pi, est=est, seeds=seeds_s)
        row = {'tag': f'baseline_lam{lam:g}', 'time': time.strftime('%Y-%m-%d %H:%M'), **res,
               'pi_file': pf, 'ckpt': ckpt, 'init': 'uniform', 'lam': lam,
               'test_nll_uniform_pi': nll_unif, 'identify_sec': round(sec, 1)}
        append_results(row, a.out)
        print(f"lam {lam:g}: acc {res['accuracy']:.3f}  test_nll {res['test_nll']:.6f}  "
              f"entropy_norm {res['entropy_norm']:.3f}  ({sec:.0f}s)", flush=True)


if __name__ == '__main__':
    main()
