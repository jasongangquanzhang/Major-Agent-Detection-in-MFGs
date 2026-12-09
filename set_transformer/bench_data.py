"""
bench_data.py -- read the fixed benchmark data in data/ (made once by make_data.py).

    cfg = load_config()                      # MFG params, n_agents, dt, split sizes
    X, seeds = load_split('train')           # X (P, n, L) float64 agent-major, seeds (P,)
    data = to_pathdata(X, pi, device)        # estimator.PathData (time-major float32), major=None

    major = load_train_major(seeds)          # TRAIN majors only, for supervised training of f

Val/test labels are not here: they live in data/labels/labels.npz and only eval.py reads them.
"""

import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
SPLITS = ('train', 'val', 'test')


def load_config():
    with open(os.path.join(DATA, 'config.json')) as f:
        return json.load(f)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_file(rel, cfg=None):
    """Raise if data/<rel> differs from the hash recorded by make_data.py."""
    cfg = cfg or load_config()
    if _sha256(os.path.join(DATA, rel)) != cfg['sha256'][rel]:
        raise RuntimeError(f"data/{rel} does not match the hash in data/config.json")


def load_split(name, verify=True):
    """X (P, n, L) float64 agent-major, seeds (P,). Order is the fixed order of data/<name>.npz."""
    assert name in SPLITS, name
    if verify:
        check_file(f'{name}.npz')
    z = np.load(os.path.join(DATA, f'{name}.npz'))
    return z['X'], z['seeds']


def load_train_major(seeds=None):
    """
    True majors of the TRAIN split only (for supervised training of f), in data/train.npz order.
    Val/test labels are not reachable from here: they stay in labels/labels.npz (eval.py only).
    """
    check_file('labels/train_major.npz')
    z = np.load(os.path.join(DATA, 'labels', 'train_major.npz'))
    if seeds is not None and not np.array_equal(z['seeds'], seeds):
        raise RuntimeError("train_major.npz and data/train.npz disagree on the path order")
    return z['major']


def make_mfg(cfg=None):
    """True MFG of the benchmark, ODEs solved. For oracle.py only; learners must not use it."""
    from mfg import MFG, MFG_config
    cfg = cfg or load_config()
    mfg = MFG(MFG_config(**cfg['mfg']))
    mfg.solve_ODE()
    return mfg


def to_pathdata(X, pi, device='cpu'):
    """agent-major numpy X (P, n, L) + beliefs pi (P, n) -> estimator.PathData (no labels)."""
    import torch
    from estimator import PathData
    Xt = torch.as_tensor(np.ascontiguousarray(np.asarray(X).transpose(0, 2, 1)),
                         dtype=torch.float32, device=device)
    pit = torch.as_tensor(np.asarray(pi), dtype=torch.float32, device=device)
    return PathData(Xt, pit, None)
