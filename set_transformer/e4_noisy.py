"""
e4_noisy.py -- how many WRONG training beliefs can PoolNet + g_pi tolerate?

    python e4_noisy.py             -> results/noisy.csv

f is trained with noisy_beliefs(eps=e): the belief is built around the true major with prob.
1-e and around a random wrong agent with prob. e. Per e: env fit on test + identify.
Result (2026-12-07): gain 0.43 / 0.41 / 0.33 / 0.23 e-3, acc 1.00 / 1.00 / 0.98 / 0.86
for e = 0 / 0.1 / 0.3 / 0.5 (the original PoolNet collapsed at e >= 0.3).
"""

from eval import env_fit
from experiment import LAMS, get_model, identify_and_score, test_set, train_set

OUT = 'results/noisy.csv'
EPS_LIST = [0.0, 0.1, 0.3, 0.5]

train = train_set()
test, seeds = test_set()
for e in EPS_LIST:
    est, ckpt = get_model('gpi', pi_pool=True, eps=e, train=train)
    fit = env_fit(est)
    print(f"e={e:g}: gain {fit['gain_1e3']:.3f}e-3", flush=True)
    for lam in LAMS:
        identify_and_score(est, test, seeds, f'gpi_eps{e:g}_lam{lam:g}', OUT, lam,
                           eps=e, ckpt=ckpt, **fit)
