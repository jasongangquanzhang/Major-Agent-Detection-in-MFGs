"""
robust_seeds.py -- 3 training seeds x 3 identify seeds, original PoolNet vs PoolNet + g_pi.
Everything else exactly as baseline.py (training, identify from near-uniform start, test split).

    python robust_seeds.py

Checkpoints: runs/baseline_eps0_seed{s}.pt (original), runs/gpi_eps0_seed{s}.pt (pi_pool=True);
existing ones are loaded, missing ones are trained. One row per run in results_seeds.csv.
"""

import os
import time
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from baseline import (BATCH, DEVICE, EPS, FLOOR, ID_LR, ID_STEPS, LR, N_STEPS, THETA_NOISE,
                      TIME_BATCH)
from bench_data import load_config, load_split, load_train_major, to_pathdata
from estimator import Estimator, noisy_beliefs
from eval import append_results, evaluate

ARCHS = {'orig': ('baseline', False), 'gpi': ('gpi', True)}
TRAIN_SEEDS = [0, 1, 2]
ID_SEEDS = [1234, 1, 2]
LAMS = [0.0, 10.0]
OUT = 'results_seeds.csv'
PREDS = 'preds/seeds'


def get_model(name, pi_pool, seed, train, dt):
    ckpt = f'runs/{name}_eps0_seed{seed}.pt'
    if os.path.exists(ckpt):
        print('load', ckpt, flush=True)
        return Estimator.load(ckpt, device=DEVICE), ckpt
    est = Estimator.init_from_train(train, dt, device=DEVICE, seed=seed, pi_pool=pi_pool)
    t0 = time.time()
    est.train(train, n_steps=N_STEPS, batch_size=BATCH, lr=LR,
              belief=partial(noisy_beliefs, eps=EPS, floor=FLOOR), eval_every=2000)
    print(f'trained {ckpt} in {time.time() - t0:.0f}s', flush=True)
    est.save(ckpt)
    return est, ckpt


def main():
    os.makedirs(PREDS, exist_ok=True)
    cfg = load_config()
    Xtr, seeds_tr = load_split('train')
    major = torch.as_tensor(load_train_major(seeds_tr))
    train = to_pathdata(Xtr, F.one_hot(major, Xtr.shape[1]).float().numpy(), device=DEVICE)
    Xs, seeds = load_split('test')
    P, n, _ = Xs.shape
    data = to_pathdata(Xs, np.full((P, n), 1.0 / n), device=DEVICE)

    for ts in TRAIN_SEEDS:
        for arch, (name, pi_pool) in ARCHS.items():
            est, ckpt = get_model(name, pi_pool, ts, train, cfg['dt'])
            for ids in ID_SEEDS:
                for lam in LAMS:
                    est.gen.manual_seed(ids)
                    t = time.time()
                    pi = est.identify(data.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR,
                                      theta_noise=THETA_NOISE, time_batch=TIME_BATCH)
                    tag = f'{arch}_ts{ts}_id{ids}_lam{lam:g}'
                    pf = f'{PREDS}/{tag}.npz'
                    np.savez(pf, pi=pi, seeds=seeds)
                    res = evaluate(pi, est=est, seeds=seeds)
                    append_results({'tag': tag, 'arch': arch, 'train_seed': ts, 'id_seed': ids,
                                    'lam': lam, **res, 'pi_file': pf, 'ckpt': ckpt,
                                    'identify_sec': round(time.time() - t, 1)}, OUT)
                    print(f"{tag:24s} acc {res['accuracy']:.2f}  rank med {res['median_rank_true']:.0f} "
                          f"mean {res['mean_rank_true']:.1f}  test_nll {res['test_nll']:.6f}", flush=True)

    df = pd.read_csv(OUT)
    s = df.groupby(['arch', 'lam'])['accuracy'].agg(['mean', 'min', 'max', 'count'])
    print('\naccuracy over 3 train seeds x 3 identify seeds\n', s.to_string())
    print('\nper train seed (mean over identify seeds)\n',
          df.pivot_table(index=['arch', 'lam'], columns='train_seed', values='accuracy').to_string())


if __name__ == '__main__':
    main()
