"""
noisy_gpi.py -- step 0 before the unsupervised alternation: how many WRONG training beliefs can
PoolNet + g_pi tolerate?  Same as dec_1.ipynb's noisy-belief sweep, but pi_pool=True and on data/.

    python noisy_gpi.py

noisy_beliefs(eps=e): with prob. 1-e the calibrated belief is built around the true major,
with prob. e around a random wrong agent. Training otherwise exactly as baseline.py (seed 0).
Per e: env fit on test (eval.env_fit) + identify from uniform on test, lambda in {0, 10}.
Rows -> results_noisy_gpi.csv.  e = 0 reuses runs/gpi_eps0_seed0.pt.

Reference, original PoolNet (result_noisy/summary_eps_sweep.csv, same test paths, seed 0):
    e = 0.1 gain 0.40e-3; e = 0.3 / 0.5 / U(0, 0.5) gain ~0.002e-3 (collapsed to blind)
"""

import os
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from baseline import (BATCH, DEVICE, FLOOR, ID_LR, ID_SEED, ID_STEPS, LR, N_STEPS, SEED,
                      THETA_NOISE, TIME_BATCH)
from bench_data import load_config, load_split, load_train_major, to_pathdata
from estimator import Estimator, noisy_beliefs
from eval import append_results, env_fit, evaluate

EPS_LIST = [0.0, 0.1, 0.3, 0.5]
LAMS = [0.0, 10.0]
OUT, PREDS = 'results_noisy_gpi.csv', 'preds/noisy_gpi'


def main():
    os.makedirs(PREDS, exist_ok=True)
    cfg = load_config()
    Xtr, seeds_tr = load_split('train')
    major = torch.as_tensor(load_train_major(seeds_tr))
    train = to_pathdata(Xtr, F.one_hot(major, Xtr.shape[1]).float().numpy(), device=DEVICE)
    Xs, seeds = load_split('test')
    P, n, _ = Xs.shape
    data = to_pathdata(Xs, np.full((P, n), 1.0 / n), device=DEVICE)

    for e in EPS_LIST:
        ckpt = f'runs/gpi_eps{e:g}_seed{SEED}.pt'
        if os.path.exists(ckpt):
            print('load', ckpt, flush=True)
            est = Estimator.load(ckpt, device=DEVICE)
        else:
            est = Estimator.init_from_train(train, cfg['dt'], device=DEVICE, seed=SEED, pi_pool=True)
            t0 = time.time()
            est.train(train, n_steps=N_STEPS, batch_size=BATCH, lr=LR,
                      belief=partial(noisy_beliefs, eps=e, floor=FLOOR), eval_every=2000)
            print(f'trained {ckpt} in {time.time() - t0:.0f}s', flush=True)
            est.save(ckpt)
        fit = env_fit(est)
        print(f"e={e:g}: nll_spike {fit['nll_spike']:.6f}  nll_uniform {fit['nll_uniform']:.6f}  "
              f"gain {fit['gain_1e3']:.3f}e-3", flush=True)
        for lam in LAMS:
            est.gen.manual_seed(ID_SEED)
            t = time.time()
            pi = est.identify(data.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR,
                              theta_noise=THETA_NOISE, time_batch=TIME_BATCH)
            tag = f'gpi_eps{e:g}_lam{lam:g}'
            pf = f'{PREDS}/{tag}.npz'
            np.savez(pf, pi=pi, seeds=seeds)
            res = evaluate(pi, est=est, seeds=seeds)
            append_results({'tag': tag, 'eps': e, 'lam': lam, **fit, **res, 'pi_file': pf,
                            'ckpt': ckpt, 'identify_sec': round(time.time() - t, 1)}, OUT)
            print(f"  {tag:18s} acc {res['accuracy']:.2f}  rank med {res['median_rank_true']:.0f} "
                  f"mean {res['mean_rank_true']:.1f}  test_nll {res['test_nll']:.6f}", flush=True)


if __name__ == '__main__':
    main()
