"""
oracle.py -- the TRUE model as a reference (numpy only).

    python oracle.py     # accuracy upper bound on test: enumerate all n hypotheses

Everything here uses the TRUE parameters stored in `mfg` (after solve_ODE) and
mirrors mfg.py's state_transtition exactly:

    major : x0' = x0 + a_0*(mbar - x0)*dt + (q_0 - phi_0)*(xbar_c - x0)*dt + sigma_0*dW
    minor : xi' = xi + a*(F*mbar + G*x0 - xi)*dt + (q - phi)*(F*xbar_c + G*x0 - xi)*dt + sigma*dW

    mbar   = empirical mean of the minors (observable from X once you know who the major is)
    xbar_c = mean-field LIMIT path from eq (4.5), used only in the control term

Two versions of "the oracle":
    exact : xbar_c = the true mean-field path (data.simulate's 3rd return value).
            This is the actual transition density of the simulator.
    X-only: xbar_c replaced by mbar. This is the best you can do from X alone
            with known parameters, and is the reference the networks are compared
            against (they only see X). The gap exact vs X-only is tiny at N=256.

The X-only oracle is also used for enumeration: xbar_c itself is driven by the
true major (its increments reveal x0 exactly), so giving it to the enumeration
would leak the answer.
"""

import numpy as np

LOG_2PI = np.log(2 * np.pi)


# ----------------------------------------------------------------------------
# Oracle transition density
# ----------------------------------------------------------------------------
def oracle_mu_sigma(mfg, X, k, xbar_ctrl=None):
    """
    X : (n, L) one path, agent-major. Hypothesis: row k is the major.
    xbar_ctrl : (L,) mean-field path for the control term (exact oracle),
                or None -> empirical minor mean (X-only oracle).
    returns mu (n, L-1), sig (n,)
    """
    X = np.asarray(X, dtype=np.float64)
    n, L = X.shape
    dt = mfg.dt
    xt = X[:, :-1]
    minors = np.ones(n, dtype=bool)
    minors[k] = False

    mbar = xt[minors].mean(axis=0)                                   # (L-1,)
    xc = mbar if xbar_ctrl is None else np.asarray(xbar_ctrl, dtype=np.float64)[:-1]
    x0 = xt[k]
    phi, phi0 = mfg.phi[:-1], mfg.phi_0[:-1]
    F, G = mfg.F, mfg.G

    mu = np.empty_like(xt)
    market_drift = F * mbar + G * x0
    market_ctrl = F * xc + G * x0
    xm = xt[minors]
    mu[minors] = xm + (mfg.a * (market_drift - xm) + (mfg.q - phi) * (market_ctrl - xm)) * dt
    mu[k] = x0 + (mfg.a_0 * (mbar - x0) + (mfg.q_0 - phi0) * (xc - x0)) * dt

    sig = np.full(n, mfg.sigma * np.sqrt(dt))
    sig[k] = mfg.sigma_0 * np.sqrt(dt)
    return mu, sig


def gauss_loglik(Y, mu, sig):
    """elementwise log N(Y; mu, sig^2); sig broadcast over rows (n,) -> (n,1)."""
    s = np.asarray(sig)[:, None]
    return -0.5 * ((Y - mu) / s) ** 2 - np.log(s) - 0.5 * LOG_2PI


def oracle_loglik(mfg, X, k, xbar_ctrl=None):
    """total log-lik of one path under hypothesis k, and number of transitions."""
    mu, sig = oracle_mu_sigma(mfg, X, k, xbar_ctrl)
    lp = gauss_loglik(np.asarray(X)[:, 1:], mu, sig)
    return lp.sum(), lp.size


def oracle_enum_loglik(mfg, X):
    """
    X-only oracle log-lik of one path for ALL N+1 hypotheses at once, O(n*L).
    Uses: with xbar_c = mbar the minor mean is x_i + dt*kap*(M_k - x_i),
    kap = a+q-phi, M_k = F*mbar_k + G*x_k, so the minor sum of squares is
        sum_{i != k} (r_i - c_k)^2 = R2 - 2 c_k R1 + n c_k^2 - (r_k - c_k)^2.
    returns (n,) total log-lik per hypothesis.
    """
    X = np.asarray(X, dtype=np.float64)
    n, L = X.shape
    dt, F, G = mfg.dt, mfg.F, mfg.G
    xt, xn = X[:, :-1], X[:, 1:]
    kap = (mfg.a + mfg.q - mfg.phi[:-1])[None, :]                    # (1, S)
    kap0 = (mfg.a_0 + mfg.q_0 - mfg.phi_0[:-1])[None, :]

    tot = xt.sum(axis=0, keepdims=True)
    mbar = (tot - xt) / (n - 1)                                       # row k: minor mean if k is major
    r = xn - xt + dt * kap * xt
    c = dt * kap * (F * mbar + G * xt)
    R1 = r.sum(axis=0, keepdims=True)
    R2 = (r ** 2).sum(axis=0, keepdims=True)
    ss_minor = R2 - 2 * c * R1 + n * c ** 2 - (r - c) ** 2
    e0 = xn - xt - dt * kap0 * (mbar - xt)

    sm = mfg.sigma * np.sqrt(dt)
    sM = mfg.sigma_0 * np.sqrt(dt)
    ll = (-(n - 1) * np.log(sm) - ss_minor / (2 * sm ** 2)
          - np.log(sM) - e0 ** 2 / (2 * sM ** 2) - 0.5 * n * LOG_2PI)
    return ll.sum(axis=1)


def enum_summary(ll, true_idx):
    """argmax prediction, correctness, rank of the true major (1 = top), margin."""
    ll = np.asarray(ll)
    pred = int(np.argmax(ll))
    rank = int(1 + (ll > ll[true_idx]).sum())
    others = np.delete(ll, true_idx)
    margin = float(ll[true_idx] - others.max())
    return pred, int(pred == true_idx), rank, margin


# ----------------------------------------------------------------------------
# Random-walk baseline: mu = x, one sigma for everyone (learns nothing)
# ----------------------------------------------------------------------------
def rw_sigma(X):
    """X (P, n, L) agent-major."""
    return float(np.diff(X, axis=2).std())


def rw_loglik(X, sig):
    X = np.asarray(X)
    lp = -0.5 * (np.diff(X, axis=1) / sig) ** 2 - np.log(sig) - 0.5 * LOG_2PI
    return lp.sum(), lp.size


# ----------------------------------------------------------------------------
# Benchmark entry point: accuracy upper bound on data/ (no labels read here)
# ----------------------------------------------------------------------------
def oracle_posterior(mfg, X):
    """
    X : (P, n, L) agent-major. Enumerate all n hypotheses with the X-only Riccati likelihood.
    returns pi (P, n) = posterior under a uniform prior = softmax(ll),
            nll (P,)  = -ll[MAP] per transition per agent (same unit as Estimator.nll),
            margin (P,) = ll[MAP] - ll[runner-up] in nats.
    """
    P, n, L = X.shape
    pis, nlls, margins = [], [], []
    for r in range(P):
        # a simulator with its own exact likelihood (e.g. NonlinearMFG) provides enum_loglik
        ll = mfg.enum_loglik(X[r]) if hasattr(mfg, 'enum_loglik') else oracle_enum_loglik(mfg, X[r])
        z = np.exp(ll - ll.max())
        pis.append(z / z.sum())
        top2 = np.sort(ll)[-2:]
        nlls.append(-top2[1] / ((L - 1) * n))
        margins.append(top2[1] - top2[0])
    return np.stack(pis), np.array(nlls), np.array(margins)


def true_mfg():
    """The TRUE model of the benchmark, ODEs solved. Oracle only; learners must not use it."""
    from data import make_mfg
    mfg = make_mfg()                         # MFG, or the subclass of the chosen benchmark ($MFG_DATA)
    mfg.solve_ODE()
    return mfg


def main():
    """Accuracy upper bound on the test split (scored by eval.py)."""
    import time
    from data import load
    from eval import evaluate
    X, seeds = load('test')
    t0 = time.time()
    pi, nll, margin = oracle_posterior(true_mfg(), X)
    res = evaluate(pi, nll=float(nll.mean()), seeds=seeds)
    print(f"oracle on test: {len(X)} paths in {time.time() - t0:.1f}s")
    print(f"  MAP margin (nats): min {margin.min():.1f}  median {np.median(margin):.1f}  max {margin.max():.1f}")
    print(f"  accuracy {res['accuracy']:.3f}  nll (MAP) {res['test_nll']:.6f}")


if __name__ == '__main__':
    main()
