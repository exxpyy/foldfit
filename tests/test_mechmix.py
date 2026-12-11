import numpy as np
import pytest
from scipy.special import expit

from foldfit.models.mechmix import Data, Fit, _config_loglik, e_step, elbo, fit, h_fun


def simulate(L=40, n_single=120, n_double=600, pi=0.25, delta=-3.0, sigma=0.3, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.random(L) < pi
    pos1 = np.stack([rng.integers(0, L, n_single), -np.ones(n_single, int)], 1)
    a = rng.integers(0, L, n_double)
    b = (a + rng.integers(1, L, n_double)) % L
    pos2 = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)
    pos = np.concatenate([pos1, pos2])
    S = rng.normal(-0.5, 1.0, len(pos))
    nz = z[pos[:, 0]] + np.where(pos[:, 1] >= 0, z[np.maximum(pos[:, 1], 0)], 0)
    y = h_fun(S + delta * nz, 0.0, 2.0, 1.5, 1.0) + rng.normal(0, sigma, len(pos))
    return Data(y, S, pos, L), z


def test_elbo_monotone_and_recovers_z():
    d, z = simulate()
    f = fit(d, n_restarts=3)
    tr = np.array(f.elbo_trace)
    assert np.all(np.diff(tr) >= -1e-6 * np.abs(tr[1:]))
    from scipy.stats import mannwhitneyu
    auc = mannwhitneyu(f.q[z], f.q[~z]).statistic / (z.sum() * (~z).sum())
    assert auc > 0.9
    assert abs(f.params["pi"] - z.mean()) < 0.15


def test_e_step_exact_for_singles():
    """With singles only, the mean-field update equals the exact per-position posterior."""
    d, _ = simulate(n_double=0, n_single=200)
    theta = np.array([0.0, np.log(2.0), np.log(1.5), 1.0, np.log(np.expm1(3.0))])
    f = Fit(theta=theta, sigma2=0.09, pi=0.25, q=np.full(d.L, 0.5))
    ll = _config_loglik(d, theta, f.sigma2, "mixture")
    e_step(d, f, ll, sweeps=1)
    for p in np.where(d.observed)[0]:
        idx = d.by_pos[p][0]
        l1 = np.log(0.25) + ll[idx, 1, 0].sum()
        l0 = np.log(0.75) + ll[idx, 0, 0].sum()
        assert f.q[p] == pytest.approx(expit(l1 - l0), abs=1e-9)
