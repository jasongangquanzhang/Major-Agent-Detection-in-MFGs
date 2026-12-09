"""
make_data.py -- build the FIXED benchmark dataset once. Refuses to run if data/ already exists.

    python make_data.py

Split = the old nn_data/ setting (same seeds, reproduced bit for bit and checked against nn_data/):
    train  seeds 1000-1099  (100 realizations)
    val    seeds 2000-2009  (10)
    test   seeds    0-49    (50)   <- the summer / slides test seeds; eval.py scores on test

Writes
    data/config.json            MFG parameters, N, seeds, split sizes, file hashes
    data/train.npz              X (P, n, L) float64, seeds (P,)        -- no labels
    data/val.npz                same
    data/test.npz               same
    data/labels/labels.npz      true major index and mean-field path xbar per split.
                                Only eval.py reads this file (xbar also reveals the major).
    data/labels/train_major.npz train majors only: allowed for supervised training of f
                                (bench_data.load_train_major). Val/test labels stay in labels.npz.

X is agent-major like utility.PathSet: X[r, j, t] = state of agent j in realization r at time t,
rows shuffled so the major's row is unknown.
"""

import hashlib
import json
import os
import sys

import numpy as np

from mfg import MFG, MFG_config
from utility import PathSet, make_example

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')

# Same regime as nn_data/.
G, A = 0.5, 5.0
MFG_PARAMS = dict(T=1.0, Ndt=512, a_0=A * G, sigma_0=1.0, c_0=0.0, epslon_0=10.0, q_0=1.0,
                  a=A, sigma=1.0, c=0.0, epslon=1.5, q=1.0, G=G)
N_MINOR = 256                       # n = N_MINOR + 1 agents per realization
SPLIT_SEEDS = {'train': list(range(1000, 1100)),
               'val': list(range(2000, 2010)),
               'test': list(range(0, 50))}
NN_DATA = {'train': 'nn_data/G0.5_train_100.npz', 'val': 'nn_data/G0.5_val_10.npz',
           'test': 'nn_data/G0.5_test_50.npz'}        # cross-check only


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if os.path.exists(DATA):
        sys.exit(f"{DATA} already exists; the benchmark data is fixed. Delete it by hand to rebuild.")

    mfg = MFG(MFG_config(**MFG_PARAMS))
    sims = {}
    for name, seeds in SPLIT_SEEDS.items():
        Xs, majors, xbars = [], [], []
        for s in seeds:
            X, xbar, idx, _ = make_example(mfg, N_MINOR, seed=int(s))
            Xs.append(X); majors.append(idx); xbars.append(xbar)
        sims[name] = (np.stack(Xs), np.asarray(majors, np.int64), np.stack(xbars), np.asarray(seeds))
        print(f"  simulated {name}: {len(seeds)}", flush=True)

    for name, path in NN_DATA.items():                       # must equal the old files exactly
        p = os.path.join(HERE, path)
        if os.path.exists(p):
            old = PathSet.load(p)
            X, major, _, seeds = sims[name]
            same = (np.array_equal(old.seeds, seeds) and np.array_equal(old.major, major)
                    and np.array_equal(old.X, X))
            print(f"  {name} == {path}: {same}")
            if not same:
                sys.exit("mismatch with nn_data/; not writing data/")

    os.makedirs(os.path.join(DATA, 'labels'))
    files, labels = {}, {}
    for name, (X, major, xbar, seeds) in sims.items():
        p = os.path.join(DATA, f'{name}.npz')
        np.savez(p, X=X, seeds=seeds)
        files[f'{name}.npz'] = sha256(p)
        labels[f'{name}_major'] = major
        labels[f'{name}_xbar'] = xbar
        labels[f'{name}_seeds'] = seeds
    p = os.path.join(DATA, 'labels', 'labels.npz')
    np.savez(p, **labels)
    files['labels/labels.npz'] = sha256(p)
    p = os.path.join(DATA, 'labels', 'train_major.npz')          # train labels only, for supervised f
    np.savez(p, major=labels['train_major'], seeds=labels['train_seeds'])
    files['labels/train_major.npz'] = sha256(p)

    cfg = {'mfg': MFG_PARAMS, 'N_minor': N_MINOR, 'n_agents': N_MINOR + 1,
           'n_steps': MFG_PARAMS['Ndt'], 'dt': MFG_PARAMS['T'] / MFG_PARAMS['Ndt'],
           'split_seeds': {k: [v[0], v[-1]] for k, v in SPLIT_SEEDS.items()},
           'split_sizes': {k: len(v) for k, v in SPLIT_SEEDS.items()},
           'eval_split': 'test',
           'layout': 'X[r, agent, time], agent rows shuffled; all labels in labels/labels.npz '
                     '(eval.py only); labels/train_major.npz = train majors for supervised training',
           'sha256': files}
    with open(os.path.join(DATA, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps(cfg['split_sizes']), 'written to', DATA)


if __name__ == '__main__':
    main()
