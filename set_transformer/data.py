"""
data.py -- all of the data: simulate it once, then load it.

    python data.py                 # build data/ once (refuses if data/ already exists)
    MFG_DATA=data_nl python data.py   # build the nonlinear benchmark data_nl/ (NonlinearMFG)
    MFG_DATA=data_nl python e5_unsup.py ...   # every module then reads data_nl/ instead of data/
    X, seeds = load('train')       # X (P, n, L) float64, X[r, j, t] = agent j of path r at time t
    major = load_train_major()     # TRAIN majors only, for supervised training of f

The agent rows of every path are shuffled, so the major's row is unknown from X.
Labels of all splits are written to data/labels/labels.npz; only eval.py reads that file.

Files in data/
    train.npz / val.npz / test.npz   X, seeds              (no labels)
    labels/labels.npz                {split}_major, {split}_xbar, {split}_seeds   (eval.py only)
    labels/train_major.npz           major, seeds          (train only)
    config.json                      the settings below, for the record
"""

import json
import os
import sys

import numpy as np

from mfg import MFG, MFG_config, NonlinearMFG

# ---- which benchmark: data/ (LQG, default) or another entry of DATASETS, chosen by $MFG_DATA
DATASETS = {'data': (MFG, {}),                                               # the LQG benchmark
            'data_nl': (NonlinearMFG, dict(s=0.2, w=0.5, beta=2.0, beta0=0.0))}  # nonlinear dynamics
DATASET = os.environ.get('MFG_DATA', 'data')
if DATASET not in DATASETS:
    sys.exit(f"MFG_DATA={DATASET!r} is not one of {list(DATASETS)}")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), DATASET)

# ---- the fixed benchmark (Section 6 regime, G = 0.5)
G, A = 0.5, 5.0
MFG_PARAMS = dict(T=1.0, Ndt=512, a_0=A * G, sigma_0=1.0, c_0=0.0, epslon_0=10.0, q_0=1.0,
                  a=A, sigma=1.0, c=0.0, epslon=1.5, q=1.0, G=G)
N_MINOR = 256                                   # n = N_MINOR + 1 agents per path
DT = MFG_PARAMS['T'] / MFG_PARAMS['Ndt']
SPLIT_SEEDS = {'train': list(range(1000, 1100)),
               'val': list(range(2000, 2010)),
               'test': list(range(0, 50))}


def simulate(mfg: MFG, n_minor: int, seed: int):
    """
    One path. Returns X (n, L) with the agent rows shuffled, the major's row index, and the
    mean-field path xbar (L,). xbar is a label too: its increments reveal the major.
    """
    np.random.seed(seed)
    xbar, x_major, x_minor, _, _ = mfg.simulate(N=n_minor, N_sim=1, do_plot=False)
    X = np.vstack([x_major[0:1], x_minor[0]])   # row 0 = major
    perm = np.random.permutation(n_minor + 1)
    return X[perm], int(np.where(perm == 0)[0][0]), xbar[0]


def make_mfg():
    """The simulator of the chosen benchmark (an MFG or a subclass), ODEs not yet solved."""
    cls, extra = DATASETS[DATASET]
    return cls(MFG_config(**MFG_PARAMS), **extra)


def build():
    if os.path.exists(DATA):
        sys.exit(f"{DATA} already exists; the data is fixed. Delete it by hand to rebuild.")
    mfg = make_mfg()
    os.makedirs(os.path.join(DATA, 'labels'))
    labels = {}
    for split, seeds in SPLIT_SEEDS.items():
        X, major, xbar = zip(*(simulate(mfg, N_MINOR, s) for s in seeds))
        np.savez(os.path.join(DATA, f'{split}.npz'), X=np.stack(X), seeds=np.asarray(seeds))
        labels.update({f'{split}_major': np.asarray(major), f'{split}_xbar': np.stack(xbar),
                       f'{split}_seeds': np.asarray(seeds)})
        print(f"  {split}: {len(seeds)} paths", flush=True)
    np.savez(os.path.join(DATA, 'labels', 'labels.npz'), **labels)
    np.savez(os.path.join(DATA, 'labels', 'train_major.npz'),
             major=labels['train_major'], seeds=labels['train_seeds'])
    with open(os.path.join(DATA, 'config.json'), 'w') as f:
        json.dump({'simulator': DATASETS[DATASET][0].__name__, 'simulator_extra': DATASETS[DATASET][1],
                   'mfg': MFG_PARAMS, 'N_minor': N_MINOR, 'dt': DT,
                   'split_seeds': {k: [v[0], v[-1]] for k, v in SPLIT_SEEDS.items()}}, f, indent=2)


def load(split):
    """X (P, n, L) float64 agent-major, seeds (P,), in the fixed order of data/<split>.npz."""
    z = np.load(os.path.join(DATA, f'{split}.npz'))
    return z['X'], z['seeds']


def load_train_major():
    """True majors of the TRAIN split, in data/train.npz order. Val/test labels are not here."""
    z = np.load(os.path.join(DATA, 'labels', 'train_major.npz'))
    assert np.array_equal(z['seeds'], np.load(os.path.join(DATA, 'train.npz'))['seeds'])
    return z['major']


if __name__ == '__main__':
    build()
