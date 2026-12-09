"""
eval.py -- the ONLY place that reads the true major labels (data/labels/labels.npz).

Input : trained beliefs pi on the test split, shape (P_test, n), rows in the order of data/test.npz,
        and (optionally) the trained model, to measure test NLL with those beliefs.
Output: top-1 accuracy, test NLL, mean entropy of pi.

    python eval.py --pi preds.npz [--ckpt model.pt] [--tag NAME --out results.csv]
    python eval.py --sanity           # pipeline check: uniform pi and the true one-hot pi

preds.npz : 'pi' (P_test, n), optional 'seeds' (P_test,) checked against data/test.npz,
            optional 'nll' (float) used as test NLL when no --ckpt is given (e.g. from oracle.py).

Python:
    from eval import evaluate
    res = evaluate(pi, est=est)          # est: estimator.Estimator or None

Metrics
  accuracy    : top-1, tie-aware: a path scores 1/k if the true major is among k tied maxima
                (uniform pi -> 1/n in expectation instead of "agent 0 always wins")
  test_nll     : est.nll on test with beliefs pi = mean over paths, transitions and agents of
                -log N(x_{t+1}; mu, sig^2)  (nats per agent per transition, lower is better)
  entropy     : mean over paths of H(pi_r) in nats; entropy_norm = entropy / log n in [0, 1]
  rank_true   : 1 + #agents with pi strictly above the true major's (1 = top); median and mean
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np

from bench_data import DATA, check_file, load_split, to_pathdata

SPLIT = 'test'                     # the only split eval.py scores
TIE_TOL = 1e-12


def _load_major(split=SPLIT, seeds=None):
    """True major per path of `split`, in file order. Private to eval.py."""
    check_file('labels/labels.npz')
    z = np.load(os.path.join(DATA, 'labels', 'labels.npz'))
    if seeds is not None and not np.array_equal(z[f'{split}_seeds'], seeds):
        raise RuntimeError("label file and data file disagree on the path order")
    return z[f'{split}_major']


def _check_pi(pi, P, n):
    pi = np.asarray(pi, dtype=np.float64)
    if pi.shape != (P, n):
        raise ValueError(f"pi must have shape {(P, n)} (test paths x agents), got {pi.shape}")
    if not np.isfinite(pi).all() or (pi < 0).any():
        raise ValueError("pi must be finite and non-negative")
    s = pi.sum(1)
    if np.abs(s - 1).max() > 1e-3:
        raise ValueError(f"rows of pi must sum to 1 (max deviation {np.abs(s - 1).max():.2e})")
    return pi / s[:, None]


def evaluate(pi, est=None, nll=None, seeds=None):
    """
    pi    : (P_test, n) beliefs, rows in data/test.npz order
    est   : estimator.Estimator to compute test NLL with pi (on est.device), or None
    nll   : test NLL computed elsewhere (used only if est is None), or None
    seeds : (P_test,) seeds that pi was computed on; checked against data/test.npz if given
    """
    X, split_seeds = load_split(SPLIT)
    if seeds is not None and not np.array_equal(np.asarray(seeds), split_seeds):
        raise RuntimeError("pi was computed on different paths / order than data/test.npz")
    P, n, _ = X.shape
    pi = _check_pi(pi, P, n)
    major = _load_major(SPLIT, split_seeds)

    top = pi.max(1, keepdims=True)
    tied = pi >= top - TIE_TOL
    acc = float((tied[np.arange(P), major] / tied.sum(1)).mean())
    p_true = pi[np.arange(P), major]
    rank = 1 + (pi > p_true[:, None] + TIE_TOL).sum(1)

    H = -(pi * np.log(np.clip(pi, 1e-300, None))).sum(1)

    if est is not None:
        test_nll = est.nll(to_pathdata(X, pi, device=est.device))
    else:
        test_nll = float(nll) if nll is not None else float('nan')

    return {'n_test': P, 'accuracy': acc, 'test_nll': test_nll,
            'entropy': float(H.mean()), 'entropy_norm': float(H.mean() / math.log(n)),
            'median_rank_true': float(np.median(rank)), 'mean_rank_true': float(rank.mean())}


def env_fit(est, spike=0.999):
    """
    Did f learn the environment, and does it use pi? (test split; labels stay inside eval.py)
      nll_spike   : test NLL with pi_major = spike, others (1-spike)/(n-1)
      nll_uniform : test NLL with uniform pi
      gain_1e3    : 1e3 * (nll_uniform - nll_spike)   (> 0: f uses pi; ~0.45 = all the info, at G=0.5)
    """
    X, seeds = load_split(SPLIT)
    P, n, _ = X.shape
    major = _load_major(SPLIT, seeds)
    pi_s = np.full((P, n), (1.0 - spike) / (n - 1))
    pi_s[np.arange(P), major] = spike
    nll_s = est.nll(to_pathdata(X, pi_s, device=est.device))
    nll_u = est.nll(to_pathdata(X, np.full((P, n), 1.0 / n), device=est.device))
    return {'nll_spike': nll_s, 'nll_uniform': nll_u, 'gain_1e3': 1e3 * (nll_u - nll_s)}


def append_results(row, path):
    """Append one row to a CSV. New columns are added to the header; old rows get blanks there."""
    rows, fields = [], []
    if os.path.exists(path):
        with open(path, newline='') as f:
            r = csv.DictReader(f)
            fields, rows = list(r.fieldnames or []), list(r)
    fields += [k for k in row if k not in fields]
    rows.append({k: row[k] for k in row})
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        w.writerows(rows)


def _sanity():
    X, seeds = load_split(SPLIT)
    P, n, _ = X.shape
    major = _load_major(SPLIT, seeds)
    onehot = np.zeros((P, n)); onehot[np.arange(P), major] = 1.0
    wrong = np.roll(onehot, 1, axis=1)
    for name, pi, want in [('uniform', np.full((P, n), 1.0 / n), 1.0 / n),
                           ('true one-hot', onehot, 1.0),
                           ('shifted one-hot', wrong, 0.0)]:
        r = evaluate(pi, seeds=seeds)
        ok = abs(r['accuracy'] - want) < 1e-9
        print(f"  {name:16s} acc {r['accuracy']:.4f} (expect {want:.4f}) "
              f"entropy {r['entropy']:.4f} norm {r['entropy_norm']:.4f}  {'OK' if ok else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pi', help='npz with key pi (P_test, n)')
    ap.add_argument('--ckpt', help='Estimator checkpoint, to compute test NLL with pi')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', help='append the result row to this CSV')
    ap.add_argument('--sanity', action='store_true')
    a = ap.parse_args()

    if a.sanity:
        _sanity()
        return
    if not a.pi:
        ap.error('--pi is required (or --sanity)')
    z = np.load(a.pi)
    est = None
    if a.ckpt:
        from estimator import Estimator
        est = Estimator.load(a.ckpt, device=a.device)
    res = evaluate(z['pi'], est=est, nll=z['nll'] if 'nll' in z else None,
                   seeds=z['seeds'] if 'seeds' in z else None)
    row = {'tag': a.tag, 'time': time.strftime('%Y-%m-%d %H:%M'), **res,
           'pi_file': a.pi, 'ckpt': a.ckpt or ''}
    print(json.dumps(row, indent=2))
    if a.out:
        append_results(row, a.out)


if __name__ == '__main__':
    main()
