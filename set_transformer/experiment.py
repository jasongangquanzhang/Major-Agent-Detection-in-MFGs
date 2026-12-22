"""
experiment.py -- settings and steps shared by every e*.py experiment.

    est, ckpt = get_model('gpi', pi_pool=True)          # load runs/gpi_eps0_seed0.pt, or train + save it
    test, seeds = test_set()                            # test paths, uniform pi
    identify_and_score(est, test, seeds, 'gpi_lam0', 'results/main.csv', lam=0.0)

get_model = the DIAGNOSTIC supervised f (e1-e4): est.fit_supervised with calibrated beliefs around
          the TRUE train major (noisy_beliefs with eps: around a wrong agent with prob. eps).
          The method itself (no labels) is est.fit_unsupervised, run by e5_unsup.py.
Identify: on test from near-uniform pi, f frozen. Scoring: eval.py (the only label reader).
To retrain a model, delete its checkpoint in runs/.
"""

import math
import os
import time
from functools import partial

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


def get_model(name, pi_pool, seed=SEED, eps=0.0, train=None, **net_kw):
    """
    Load runs/{name}_eps{eps}_seed{seed}.pt, or train it (supervised) and save it.
    net_kw go to Estimator (e.g. arch='lin', linear=True); they are NOT checked against a loaded ckpt.
    """
    ckpt = f'{RUNS}/{name}_eps{eps:g}_seed{seed}.pt'
    if os.path.exists(ckpt):
        print('load', ckpt, flush=True)
        return Estimator.load(ckpt, device=DEVICE), ckpt
    if train is None:
        train = train_set()
    est = Estimator.init_from_train(train.X, DT, device=DEVICE, seed=seed, pi_pool=pi_pool, **net_kw)
    t0 = time.time()
    est.fit_supervised(train, N_STEPS, BATCH, LR, belief=partial(noisy_beliefs, eps=eps, floor=FLOOR))
    print(f'trained {ckpt} in {time.time() - t0:.0f}s', flush=True)
    os.makedirs(RUNS, exist_ok=True)
    est.save(ckpt)
    return est, ckpt


def identify_and_score(est, test, seeds, tag, out, lam, id_seed=ID_SEED, id_steps=ID_STEPS,
                       time_batch=TIME_BATCH, **extra):
    """Identify pi on test from near-uniform, score it with eval.py, append one row to `out`."""
    est.gen.manual_seed(id_seed)
    t0 = time.time()
    pi = est.identify(test.X, id_steps, lam, ID_LR, THETA_NOISE, time_batch)
    res = evaluate(pi, est=est, seeds=seeds)
    append_results({'tag': tag, 'time': time.strftime('%Y-%m-%d %H:%M'), 'lam': lam,
                    'id_seed': id_seed, 'id_steps': id_steps, 'time_batch': time_batch, **extra, **res,
                    'identify_sec': round(time.time() - t0, 1)}, out)
    print(f"{tag:26s} acc {res['accuracy']:.2f}  rank med {res['median_rank_true']:.0f} "
          f"mean {res['mean_rank_true']:.1f}  test_nll {res['test_nll']:.6f}  "
          f"H {res['entropy_norm']:.3f}", flush=True)
    return res


@torch.no_grad()
def pma_stats(net, X, pi, major_LOG=None, n_paths=20, n_times=16):
    """
    What the PMA seeds attend to (diagnostic; no gradient, no random numbers, so it does not
    change training). Fixed subset: the first n_paths paths, n_times evenly spaced time steps.
    pi (P, n) is the belief fed to f (the model's own pi; argmax = the believed major).
    Per seed s:
      att_H{s}      normalized attention entropy, 1 = uniform over agents (a mean-field reader)
      att_top{s}    attention mass on argmax pi (the believed major)
      att_true{s}_LOG  attention mass on the true major (only if major_LOG is given; logging only)
      seed_norm{s}  |seed_s|;  seed_cos  cosine between the two seed vectors (raw parameters)
    """
    P, L, n = X.shape
    r = torch.arange(min(n_paths, P), device=X.device)
    t = torch.linspace(0, L - 2, n_times, device=X.device).round().long()
    R, T = r.repeat_interleave(len(t)), t.repeat(len(r))
    was_training = net.training
    net.eval()
    net(X[R, T], pi[R], T.float() / (L - 1))
    net.train(was_training)
    att = net.last_att                                                 # (B, S, n)
    H = -(att * torch.log(att.clamp_min(1e-30))).sum(-1) / math.log(n)  # (B, S)
    top = pi[R].argmax(1)
    out = {}
    for s in range(att.shape[1]):
        out[f'att_H{s}'] = float(H[:, s].mean())
        out[f'att_top{s}'] = float(att[torch.arange(len(R)), s, top].mean())
        if major_LOG is not None:
            m = torch.as_tensor(major_LOG, device=X.device)[R]
            out[f'att_true{s}_LOG'] = float(att[torch.arange(len(R)), s, m].mean())
    seeds = net.seeds.detach()
    for s in range(seeds.shape[0]):
        out[f'seed_norm{s}'] = float(seeds[s].norm())
    if seeds.shape[0] == 2:
        out['seed_cos'] = float(F.cosine_similarity(seeds[0], seeds[1], dim=0))
    return out
