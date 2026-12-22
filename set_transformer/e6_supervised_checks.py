"""
e6_supervised_checks.py -- DIAGNOSTIC (supervised, like e1-e4) for the 2026-12-09 unsupervised runs:
can f represent the environment when it is told the true train major? Separates "f cannot learn it"
from "the unsupervised alternation does not find it".

    python e6_supervised_checks.py lin                    # LinearNet (linear in states), LQG data
    MFG_DATA=data_nl python e6_supervised_checks.py gpi   # PoolNet + g_pi, nonlinear data
    MFG_DATA=data_nl python e6_supervised_checks.py gpi_big          # 2x wider PoolNet
    MFG_DATA=data_nl python e6_supervised_checks.py gpi --id_steps 300 --time_batch 0   # identify
                                                         # on ALL time steps (0 = all), 2x steps
    -> runs/<prefix><name>_eps0_seed0.pt, results/main.csv rows <prefix><name>_sup_lam*, prefix 'nl_' on data_nl
"""

import argparse

from data import DATASET
from eval import env_fit
from experiment import LAMS, get_model, identify_and_score, test_set

MODELS = {'lin': dict(pi_pool=True, arch='lin'),          # pi_pool unused by LinearNet; input n*pi
          'lin_rawpi': dict(pi_pool=True, arch='lin', lin_pi_n=False),   # input pi (first version)
          'gpi': dict(pi_pool=True),
          'gpi_linear': dict(pi_pool=True, linear=True),
          'gpi_big': dict(pi_pool=True, d=64, hidden=128)}

ap = argparse.ArgumentParser()
ap.add_argument('name', choices=list(MODELS))
ap.add_argument('--id_steps', type=int, default=None)
ap.add_argument('--time_batch', type=int, default=None, help='0 = all time steps')
a = ap.parse_args()
name = a.name
prefix = '' if DATASET == 'data' else 'nl_'
id_kw, suffix = {}, ''
if a.id_steps is not None:
    id_kw['id_steps'] = a.id_steps; suffix += f'_ids{a.id_steps}'
if a.time_batch is not None:
    id_kw['time_batch'] = a.time_batch or None; suffix += f'_tb{a.time_batch or "all"}'
est, ckpt = get_model(prefix + name, **MODELS[name])
fit = env_fit(est)
print(f"env fit on test: gain {fit['gain_1e3']:.3f}e-3", flush=True)
test, seeds = test_set()
for lam in LAMS:
    identify_and_score(est, test, seeds, f'{prefix}{name}_sup{suffix}_lam{lam:g}', 'results/main.csv',
                       lam, ckpt=ckpt, **fit, train=f'supervised data={DATASET}', **id_kw)
