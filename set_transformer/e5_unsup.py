"""
e5_unsup.py -- unsupervised alternating training of f (PoolNet + g_pi) and the train beliefs.
No labels enter any gradient or any model choice. Train labels are read ONLY for the *_LOG columns.

    python e5_unsup.py [--K 60 --n_id 5 --n_env 100 --lam 0 --seed 0 --tag unsup_gpi]
    -> runs/<tag>_seed<s>.pt, _history.csv, _theta.npz;  results/main.csv rows <tag>_seed<s>_lam*

Setup
    f      : PoolNet(pi_pool=True), last layer zero (starts as a random walk); scales from train X
    theta_r: one logit vector per TRAIN path, 0.01 N(0, I) (near uniform); pi_r = softmax(theta_r)
Loop K times
    identity step  : f frozen; n_id Adam steps on all theta_r (persistent Adam, lr ID_LR)
                     maximize  J_r(pi_r) - lam * H(pi_r) / log n,  J on TIME_BATCH random steps
    transition step: theta frozen; n_env Adam steps on f (persistent Adam, lr LR), batch BATCH (r, t),
                     belief = calibrated_beliefs around k ~ Categorical(pi_r)
                     (the supervised e2 uses the true one-hot here instead)
After the loop (last weights): env fit on test, identify on test from uniform.
Result (2026-12-07, seed 0): train acc_LOG 0.01 -> 1.00 by iter 35; test acc 0.98 / 0.98,
gain 0.386e-3 (supervised 0.432).
"""

import argparse
import csv
import math
import os
import time

import numpy as np
import torch

from data import DT, load, load_train_major
from estimator import Estimator, PathData, gauss_lp, noisy_beliefs
from eval import env_fit
from experiment import (BATCH, DEVICE, FLOOR, ID_LR, LAMS, LR, RUNS, THETA_NOISE, TIME_BATCH,
                        identify_and_score, test_set)


def identity_step(est, X, theta, opt, n_steps, lam, time_batch=TIME_BATCH, chunk=4):
    """f frozen; n_steps updates of theta (P, n) with the persistent optimizer opt."""
    P, L, n = X.shape
    S = L - 1
    for p in est.net.parameters():
        p.requires_grad_(False)
    est.net.eval()
    log_n = math.log(n)
    try:
        for _ in range(n_steps):
            Tp = S if time_batch is None else min(time_batch, S)
            tidx = torch.randperm(S, generator=est.gen)[:Tp].to(est.device)
            tau = tidx.float() / S
            opt.zero_grad()
            for r0 in range(0, P, chunk):
                r1 = min(r0 + chunk, P)
                c = r1 - r0
                pi = torch.softmax(theta[r0:r1], dim=1)
                x, y = X[r0:r1][:, tidx], X[r0:r1][:, tidx + 1]
                mu, sig = est.net(x.reshape(c * Tp, n),
                                  pi[:, None, :].expand(c, Tp, n).reshape(c * Tp, n), tau.repeat(c))
                J = gauss_lp(y.reshape(c * Tp, n), mu, sig).view(c, Tp * n).sum(1) * (S / Tp)
                H = -(pi * torch.log(pi + 1e-12)).sum(1) / log_n
                (-(J - lam * H).sum()).backward()
            opt.step()
    finally:
        for p in est.net.parameters():
            p.requires_grad_(True)


def transition_step(est, X, pi, opt, n_steps, belief):
    """theta frozen; n_steps updates of f with the persistent optimizer opt. Returns mean NLL."""
    P, L, n = X.shape
    S = L - 1
    est.net.train()
    tot = 0.0
    for _ in range(n_steps):
        r = torch.randint(P, (BATCH,), generator=est.gen).to(est.device)
        t = torch.randint(S, (BATCH,), generator=est.gen).to(est.device)
        pi_in = belief(pi[r], est.gen)
        mu, sig = est.net(X[r, t], pi_in, t.float() / S)
        loss = -gauss_lp(X[r, t + 1], mu, sig).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item()
    return tot / n_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=60)
    ap.add_argument('--n_id', type=int, default=5)
    ap.add_argument('--n_env', type=int, default=100)
    ap.add_argument('--lam', type=float, default=0.0, help='entropy weight in the identity step')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='unsup_gpi')
    a = ap.parse_args()
    run = f'{RUNS}/{a.tag}_seed{a.seed}'
    os.makedirs(RUNS, exist_ok=True)

    Xtr, seeds_tr = load('train')
    train = PathData.from_numpy(Xtr, device=DEVICE)                      # uniform pi, never used
    est = Estimator.init_from_train(train, DT, device=DEVICE, seed=a.seed, pi_pool=True)
    X = train.X                                                          # (P, L, n) time-major
    P, _, n = X.shape

    theta = (torch.randn(P, n, generator=est.gen) * THETA_NOISE).to(DEVICE).requires_grad_(True)
    opt_theta = torch.optim.Adam([theta], lr=ID_LR)
    opt_phi = torch.optim.Adam(est.net.parameters(), lr=LR)
    belief = lambda p, g: noisy_beliefs(p, g, eps=0.0, floor=FLOOR)

    major_LOG = load_train_major()                                     # logging only
    hist, t0 = [], time.time()
    for k in range(1, a.K + 1):
        identity_step(est, X, theta, opt_theta, a.n_id, a.lam)
        pi = torch.softmax(theta.detach(), dim=1)
        nll = transition_step(est, X, pi, opt_phi, a.n_env, belief)

        p = pi.cpu().numpy()
        p_true = p[np.arange(P), major_LOG]
        H = -(p * np.log(np.clip(p, 1e-300, None))).sum(1) / math.log(n)
        rec = {'iter': k, 'phi_steps': k * a.n_env, 'train_nll': nll,
               'max_pi_mean': float(p.max(1).mean()), 'entropy_norm_mean': float(H.mean()),
               'acc_LOG': float((p.argmax(1) == major_LOG).mean()),
               'pi_true_mean_LOG': float(p_true.mean()),
               'pi_true_over_uniform_LOG': float(p_true.mean() * n),
               'sec': round(time.time() - t0, 1)}
        hist.append(rec)
        if k % 5 == 0 or k == 1:
            print(f"iter {k:3d}  train_nll {nll:.6f}  max_pi {rec['max_pi_mean']:.4f}  "
                  f"H {rec['entropy_norm_mean']:.3f}  | LOG acc {rec['acc_LOG']:.2f}  "
                  f"pi_true x n {rec['pi_true_over_uniform_LOG']:.2f}  ({rec['sec']:.0f}s)", flush=True)

    with open(f'{run}_history.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    est.save(f'{run}.pt')
    np.savez(f'{run}_theta.npz', theta=theta.detach().cpu().numpy(), seeds=seeds_tr)

    fit = env_fit(est)
    print(f"env fit on test: gain {fit['gain_1e3']:.3f}e-3", flush=True)
    test, seeds = test_set()
    for lam in LAMS:
        identify_and_score(est, test, seeds, f'{a.tag}_seed{a.seed}_lam{lam:g}', 'results/main.csv',
                           lam, ckpt=f'{run}.pt', **fit,
                           train=f'unsupervised K={a.K} n_id={a.n_id} n_env={a.n_env} lam_id={a.lam}',
                           train_acc_LOG=hist[-1]['acc_LOG'])


if __name__ == '__main__':
    main()
