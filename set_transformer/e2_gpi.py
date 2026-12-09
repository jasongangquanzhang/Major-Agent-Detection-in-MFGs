"""
e2_gpi.py -- PoolNet + g_pi (belief-weighted pooling, pi_pool=True). Everything else as e1.

    python e2_gpi.py               -> results/main.csv rows gpi_lam*

g_pi = sum_j pi_j W_pi h_j, linear in pi: f reacts to small changes of pi even near uniform,
so identify gets a useful gradient from the uniform start.
Result (2026-12-07): acc 1.00 / 1.00.
"""

from experiment import LAMS, get_model, identify_and_score, test_set

est, ckpt = get_model('gpi', pi_pool=True)
test, seeds = test_set()
for lam in LAMS:
    identify_and_score(est, test, seeds, f'gpi_lam{lam:g}', 'results/main.csv', lam, ckpt=ckpt)
