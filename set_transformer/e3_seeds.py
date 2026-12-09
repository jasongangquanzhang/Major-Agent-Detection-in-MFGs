"""
e3_seeds.py -- robustness: 3 training seeds x 3 identify seeds, original PoolNet vs + g_pi.

    python e3_seeds.py             -> results/seeds.csv, one row per run, summary printed

Result (2026-12-07): g_pi 18/18 runs acc 1.00; original mean 0.39 (0.14 - 0.58),
variance mostly from the training seed.
"""

import pandas as pd

from experiment import LAMS, get_model, identify_and_score, test_set, train_set

OUT = 'results/seeds.csv'
ARCHS = {'orig': ('baseline', False), 'gpi': ('gpi', True)}
TRAIN_SEEDS = [0, 1, 2]
ID_SEEDS = [1234, 1, 2]

train = train_set()
test, seeds = test_set()
for ts in TRAIN_SEEDS:
    for arch, (name, pi_pool) in ARCHS.items():
        est, ckpt = get_model(name, pi_pool, seed=ts, train=train)
        for ids in ID_SEEDS:
            for lam in LAMS:
                identify_and_score(est, test, seeds, f'{arch}_ts{ts}_id{ids}_lam{lam:g}', OUT, lam,
                                   id_seed=ids, arch=arch, train_seed=ts, ckpt=ckpt)

df = pd.read_csv(OUT)
print('\naccuracy over train x identify seeds\n',
      df.groupby(['arch', 'lam'])['accuracy'].agg(['mean', 'min', 'max', 'count']).to_string())
