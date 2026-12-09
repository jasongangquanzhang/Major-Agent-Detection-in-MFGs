"""
inspect_pma.py -- do the 2 PMA seeds split the work (one mean-field reader, one major reader)?
On train paths. pi fed to f: the unsupervised model's own learned pi (runs/<tag>_theta.npz),
or one-hot on the true train major for the supervised diagnostics (as in their training).
Train labels also give the att_true*_LOG columns (logging only).

    python inspect_pma.py
"""

import numpy as np
import torch
import torch.nn.functional as F

from data import load, load_train_major
from estimator import Estimator, PathData
from experiment import DEVICE, RUNS, pma_stats

MODELS = [('baseline (sup, no g_pi)', 'baseline_eps0_seed0', None),
          ('gpi (sup)', 'gpi_eps0_seed0', None)] + \
         [(f'unsup seed {s}', f'unsup_gpi_seed{s}', f'unsup_gpi_seed{s}_theta.npz') for s in range(3)]


def main():
    Xtr, _ = load('train')
    X = PathData.from_numpy(Xtr, device=DEVICE).X
    P, L, n = X.shape
    major = load_train_major()
    onehot = F.one_hot(torch.as_tensor(major), n).float().to(DEVICE)
    print(f"{'model':26s} {'seed':>4s} {'att_H':>6s} {'att_top':>8s} {'att_true':>9s}   (uniform = {1/n:.4f})")
    for name, ck, th in MODELS:
        est = Estimator.load(f'{RUNS}/{ck}.pt', device=DEVICE)
        if th is None:
            pi = onehot
        else:
            pi = torch.softmax(torch.as_tensor(np.load(f'{RUNS}/{th}')['theta']), 1).to(DEVICE)
        st = pma_stats(est.net, X, pi, major, n_paths=P, n_times=32)
        for s in range(2):
            print(f"{name:26s} {s:4d} {st[f'att_H{s}']:6.3f} {st[f'att_top{s}']:8.4f} "
                  f"{st[f'att_true{s}_LOG']:9.4f}")
        print(f"{'':26s} seed_cos {st['seed_cos']:+.3f}  |seed| {st['seed_norm0']:.2f} {st['seed_norm1']:.2f}"
              f"  temp {est.net.log_temp.exp().item():.2f}")
        # by time: early / middle / late thirds
        rows = []
        for a, b in [(0, L // 3), (L // 3, 2 * L // 3), (2 * L // 3, L)]:
            st_t = pma_stats(est.net, X[:, a:b], pi, major, n_paths=P, n_times=16)
            rows.append(' '.join(f"s{s}:H{st_t[f'att_H{s}']:.3f}/top{st_t[f'att_top{s}']:.3f}"
                                 for s in range(2)))
        print(f"{'':26s} by time thirds: " + '  |  '.join(rows))


if __name__ == '__main__':
    main()
