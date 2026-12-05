import numpy as np
from mfg import MFG


def make_example(mfg: MFG, N: int, seed=None):
    if seed is not None:
        np.random.seed(seed)
    x_bar, x_major, x_minor, u_major, u_minor = mfg.simulate(N=N, N_sim=1, do_plot=False)
    # stack major as row 0, then minors
    X_ordered = np.vstack([x_major[0:1, :], x_minor[0, :, :]])   # (N+1, Ndt)
    u_ordered = np.vstack([u_major[0:1, :], u_minor[0, :, :]])   # (N+1, Ndt)
    perm = np.random.permutation(N + 1)
    X = X_ordered[perm]
    u = u_ordered[perm]
    true_idx = int(np.where(perm == 0)[0][0])                    # where major landed
    return X, x_bar[0], true_idx, u                                # x_bar[0]: (Ndt,)


class PathSet:
    """
    Nsim simulated paths, agent-major like make_example:
        X     : (Nsim, N+1, Ndt)  shuffled agent trajectories
        major : (Nsim,)             row index of the major in each path
        xbar  : (Nsim, Ndt)       mean-field limit path (NOT given to the networks)
        seeds : (Nsim,)
    """

    def __init__(self, X, major, xbar, seeds):
        self.X = np.asarray(X, dtype=np.float64)
        self.major = np.asarray(major, dtype=np.int64)
        self.xbar = np.asarray(xbar, dtype=np.float64)
        self.seeds = np.asarray(seeds, dtype=np.int64)

    def __len__(self):
        return self.X.shape[0]

    def subset(self, idx):
        """PathSet with only the paths in idx (slice, list or array)."""
        return PathSet(self.X[idx], self.major[idx], self.xbar[idx], self.seeds[idx])

    @classmethod
    def simulate(cls, mfg, N, seeds, verbose=True):
        Xs, majors, xbars = [], [], []
        seeds = list(seeds)
        for j, s in enumerate(seeds):
            X, xbar, idx, _ = make_example(mfg, N, seed=int(s))
            Xs.append(X); majors.append(idx); xbars.append(xbar)
            if verbose and (j + 1) % 20 == 0:
                print(f"    simulated {j + 1}/{len(seeds)} paths", flush=True)
        return cls(np.stack(Xs), majors, np.stack(xbars), seeds)

    def save(self, path):
        np.savez(path, X=self.X, major=self.major, xbar=self.xbar, seeds=self.seeds)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z['X'], z['major'], z['xbar'], z['seeds'])

