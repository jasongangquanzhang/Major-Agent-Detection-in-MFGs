"""
e1_baseline.py -- original PoolNet (no g_pi): can identify find the major from uniform pi?

    python e1_baseline.py          -> results/main.csv rows baseline_lam*

Result (2026-12-07): acc 0.46 / 0.50 (lam 0 / 10). Lower bound for everything else.
"""

from experiment import LAMS, get_model, identify_and_score, test_set

est, ckpt = get_model('baseline', pi_pool=False)
test, seeds = test_set()
for lam in LAMS:
    identify_and_score(est, test, seeds, f'baseline_lam{lam:g}', 'results/main.csv', lam, ckpt=ckpt)
