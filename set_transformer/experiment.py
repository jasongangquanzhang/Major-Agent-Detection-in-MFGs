"""
experiment.py -- settings and steps shared by every e*.py experiment.

    est, ckpt = get_model('gpi', pi_pool=True)          # load runs/gpi_eps0_seed0.pt, or train + save it
    test, seeds = test_set()                            # test paths, uniform pi
    identify_and_score(est, test, seeds, 'gpi_lam0', 'results/main.csv', lam=0.0)

Training: f on train, supervised through calibrated beliefs around the TRUE train major
          (noisy_beliefs with eps: built around a wrong agent with prob. eps). Last weights kept.
Identify: on test from near-uniform pi, f frozen. Scoring: eval.py (the only label reader).
To retrain a model, delete its checkpoint in runs/.
"""

import os
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from data import DT, load, load_train_major
from estimator import Estimator, PathData, noisy_beliefs
from eval import append_results, evaluate

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
RUNS = 'runs'

# training f
SEED = 0                      # training seed
N_STEPS, BATCH, LR = 6000, 256, 1e-3
FLOOR = (0.01, 1.0)           # calibrated_beliefs floor
# identify pi
ID_SEED = 1234
ID_STEPS, ID_LR, THETA_NOISE, TIME_BATCH = 150, 0.05, 0.01, 128
LAMS = [0.0, 10.0]            # entropy weight


def train_set():
    """Train paths with pi = one-hot on the true major."""
    X, _ = load('train')
    onehot = F.one_hot(torch.as_tensor(load_train_major()), X.shape[1]).float().numpy()
    return PathData.from_numpy(X, onehot, device=DEVICE)


def test_set():
    """Test paths with uniform pi, and their seeds (eval.py checks them)."""
    X, seeds = load('test')
    return PathData.from_numpy(X, device=DEVICE), seeds


def get_model(name, pi_pool, seed=SEED, eps=0.0, train=None):
    """Load runs/{name}_eps{eps}_seed{seed}.pt, or train it (supervised) and save it."""
    ckpt = f'{RUNS}/{name}_eps{eps:g}_seed{seed}.pt'
    if os.path.exists(ckpt):
        print('load', ckpt, flush=True)
        return Estimator.load(ckpt, device=DEVICE), ckpt
    if train is None:
        train = train_set()
    est = Estimator.init_from_train(train, DT, device=DEVICE, seed=seed, pi_pool=pi_pool)
    t0 = time.time()
    est.train(train, n_steps=N_STEPS, batch_size=BATCH, lr=LR,
              belief=partial(noisy_beliefs, eps=eps, floor=FLOOR), eval_every=2000)
    print(f'trained {ckpt} in {time.time() - t0:.0f}s', flush=True)
    os.makedirs(RUNS, exist_ok=True)
    est.save(ckpt)
    return est, ckpt


def identify_and_score(est, test, seeds, tag, out, lam, id_seed=ID_SEED, **extra):
    """Identify pi on test from near-uniform, score it with eval.py, append one row to `out`."""
    est.gen.manual_seed(id_seed)
    t0 = time.time()
    pi = est.identify(test.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR, theta_noise=THETA_NOISE,
                      time_batch=TIME_BATCH)
    res = evaluate(pi, est=est, seeds=seeds)
    append_results({'tag': tag, 'time': time.strftime('%Y-%m-%d %H:%M'), 'lam': lam,
                    'id_seed': id_seed, **extra, **res,
                    'identify_sec': round(time.time() - t0, 1)}, out)
    print(f"{tag:26s} acc {res['accuracy']:.2f}  rank med {res['median_rank_true']:.0f} "
          f"mean {res['mean_rank_true']:.1f}  test_nll {res['test_nll']:.6f}  "
          f"H {res['entropy_norm']:.3f}", flush=True)
    return res
