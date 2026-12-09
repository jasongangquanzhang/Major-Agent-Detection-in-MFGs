"""
init_b.py -- initialization B: model-free influence score as the identify start.
Same f (runs/baseline_eps0_seed0.pt), test paths, identify settings and seed as baseline.py / init_a.py.
No labels, no f, no model parameters in the score.

    python init_b.py

Influence score of agent j in one path X (n, L):
    m_{-j,t} = mean of all agents except j                      (n, L)
    d_{j,t}  = x_{j,t} - m_{-j,t}                                how far j is from the others
    y_{j,t}  = (m_{-j,t+1} - m_{-j,t}) / dt                      how fast the others move
    score_j  = t-statistic of the OLS slope of y_j on d_j (with intercept), over t = 0..S-1
In the LQG model minors are pulled toward F*mbar + G*x0, so only the major's deviation moves
the others systematically (slope ~ kappa*G > 0); a single minor moves them by O(1/n).

theta0 = c * z, z = standardized score, c set per path so that max softmax(c z) = TARGET.
Rows appended to results.csv:
    B_initonly_t*            pi0 scored directly (argmax = argmax of the score), no GD
    B_infl_adam_t*_lam*      influence start + Adam (the baseline optimizer)
"""

import time

import numpy as np

from baseline import DEVICE, ID_LR, ID_SEED, ID_STEPS, THETA_NOISE, TIME_BATCH
from bench_data import load_config, load_split, to_pathdata
from estimator import Estimator
from eval import append_results, evaluate
from init_a import scale_to_target, softmax_rows

CKPT = 'runs/baseline_eps0_seed0.pt'
LAMS = [0.0, 10.0]
TARGETS = [0.01, 0.03, 0.1]
OUT, PREDS = 'results.csv', 'preds'


def influence_score(X, dt):
    """X (n, L) one path, agent-major -> (n,) t-statistic of the slope of y_j on d_j."""
    X = np.asarray(X, dtype=np.float64)
    n, L = X.shape
    m = (X.sum(0, keepdims=True) - X) / (n - 1)                  # (n, L) mean of the others
    d = (X - m)[:, :-1]                                          # (n, S)
    y = np.diff(m, axis=1) / dt                                  # (n, S)
    S = d.shape[1]
    dc = d - d.mean(1, keepdims=True)
    yc = y - y.mean(1, keepdims=True)
    sxx = (dc ** 2).sum(1)
    beta = (dc * yc).sum(1) / sxx
    resid = yc - beta[:, None] * dc
    se = np.sqrt((resid ** 2).sum(1) / (S - 2) / sxx)
    return beta / se


def main():
    cfg = load_config()
    est = Estimator.load(CKPT, device=DEVICE)
    Xs, seeds = load_split('test')
    P, n, _ = Xs.shape
    data = to_pathdata(Xs, np.full((P, n), 1.0 / n), device=DEVICE)

    t0 = time.time()
    score = np.stack([influence_score(Xs[r], cfg['dt']) for r in range(P)])
    print(f'influence score: {time.time() - t0:.2f}s', flush=True)
    np.savez(f'{PREDS}/B_influence_score.npz', score=score, seeds=seeds)
    Z = (score - score.mean(1, keepdims=True)) / score.std(1, keepdims=True)
    top2 = np.sort(Z, 1)[:, -2:]
    print(f'z of top agent: median {np.median(top2[:, 1]):.1f}; gap top - 2nd: '
          f'min {np.min(top2[:, 1] - top2[:, 0]):.2f}  median {np.median(top2[:, 1] - top2[:, 0]):.2f}')
    theta0 = {t: np.stack([scale_to_target(Z[r], t) * Z[r] for r in range(P)]) for t in TARGETS}

    def record(tag, pi, **extra):
        pf = f'{PREDS}/{tag}.npz'
        np.savez(pf, pi=pi, seeds=seeds)
        res = evaluate(pi, est=est, seeds=seeds)
        append_results({'tag': tag, 'time': time.strftime('%Y-%m-%d %H:%M'), **res,
                        'pi_file': pf, 'ckpt': CKPT, **extra}, OUT)
        print(f"{tag:26s} acc {res['accuracy']:.3f}  rank med {res['median_rank_true']:.0f} "
              f"mean {res['mean_rank_true']:.1f}  test_nll {res['test_nll']:.6f}  "
              f"entropy_norm {res['entropy_norm']:.3f}", flush=True)

    for t in TARGETS:
        record(f'B_initonly_t{t:g}', softmax_rows(theta0[t]), init='influence', init_target=t)
    for t in TARGETS:
        for lam in LAMS:
            est.gen.manual_seed(ID_SEED)
            t1 = time.time()
            pi = est.identify(data.X, n_steps=ID_STEPS, lam=lam, lr=ID_LR, theta_noise=THETA_NOISE,
                              time_batch=TIME_BATCH, theta0=theta0[t], optimizer='adam')
            record(f'B_infl_adam_t{t:g}_lam{lam:g}', pi, init='influence', init_target=t, lam=lam,
                   optimizer='adam', identify_sec=round(time.time() - t1, 1))


if __name__ == '__main__':
    main()
