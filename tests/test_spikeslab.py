"""Correctness checks for the spike-and-slab mechanism model.

Covers the two things PROJECT.md requires of an EM fit: the objective never decreases, and the
parameters are recovered from data simulated under the model.
"""
from __future__ import annotations

import numpy as np
import pytest
from foldfit.evaluate import auroc

from foldfit.models import spikeslab as ss


def simulate(L=60, n_single_per_pos=3, n_double=1200, pi=0.3, alpha=1.5,
             tau=1.5, sigma=0.25, seed=0):
    """Draw an assay from the generative model."""
    rng = np.random.default_rng(seed)
    z = (rng.random(L) < pi).astype(int)
    beta = rng.normal(0, tau, L) * z

    pos, S = [], []
    for p in range(L):
        for _ in range(n_single_per_pos):
            pos.append([p, -1])
            S.append(rng.normal(0, 1))
    for _ in range(n_double):
        a, b = rng.choice(L, 2, replace=False)
        pos.append([a, b])
        S.append(rng.normal(0, 1))
    pos = np.array(pos)
    S = np.array(S)

    phi = alpha * S + np.where(pos[:, 0] >= 0, beta[pos[:, 0]], 0.0)
    phi = phi + np.where(pos[:, 1] >= 0, beta[np.maximum(pos[:, 1], 0)], 0.0)
    b0, b1, c = -1.0, 2.0, 0.3
    y = ss.h_fun(phi, b0, b1, c) + rng.normal(0, sigma, len(phi))
    return ss.Data(y=y, S=S, pos=pos, L=L), z, beta, alpha


def test_elbo_never_decreases():
    d, *_ = simulate(seed=1)
    f = ss.fit(d, mode="full", n_restarts=1, max_iter=40)
    tr = np.array(f.elbo_trace)
    assert np.all(np.diff(tr) >= -1e-5 * np.maximum(1.0, np.abs(tr[:-1])))


@pytest.mark.parametrize("mode", ss.MODES)
def test_every_mode_runs_and_is_monotone(mode):
    d, *_ = simulate(L=30, n_double=300, seed=2)
    f = ss.fit(d, mode=mode, n_restarts=1, max_iter=25)
    tr = np.array(f.elbo_trace)
    assert np.all(np.diff(tr) >= -1e-5 * np.maximum(1.0, np.abs(tr[:-1])))
    assert np.isfinite(f.elbo_trace[-1])


def test_recovers_latent_labels_and_alpha():
    d, z, beta, alpha = simulate(seed=3)
    f = ss.fit(d, mode="full", n_restarts=3, max_iter=80)
    score = auroc(f.q, z)   # project signature is auroc(score, label)
    assert score > 0.8, f"label recovery AUROC {score:.3f}"
    assert f.params["alpha"] > 0.5 * alpha, f"alpha {f.params['alpha']:.3f} vs true {alpha}"
    assert abs(f.params["alpha"] - alpha) < 0.6 * alpha


def test_alpha_near_zero_when_fold_carries_nothing():
    """If S is pure noise, the fitted coefficient on it should collapse toward 0."""
    d, z, beta, alpha = simulate(seed=4)
    rng = np.random.default_rng(99)
    d_noise = ss.Data(y=d.y, S=rng.normal(0, 1, len(d.y)), pos=d.pos, L=d.L)
    f = ss.fit(d_noise, mode="full", n_restarts=3, max_iter=80)
    assert abs(f.params["alpha"]) < 0.5, f"alpha {f.params['alpha']:.3f} should be near 0"


def test_ensemble_only_ignores_positions():
    d, *_ = simulate(L=30, n_double=300, seed=5)
    f = ss.fit(d, mode="ensemble_only", n_restarts=1, max_iter=25)
    assert np.allclose(f.q, 0.0)
    assert f.pi == 0.0


# --- predictive density at positions never seen in training (position-level CV) -------------

def _fitted(mode="full", seed=4):
    d, *_ = simulate(L=30, n_double=300, seed=seed)
    return d, ss.fit(d, mode=mode, n_restarts=1, max_iter=30)


def test_integrated_equals_plugin_when_nothing_is_unseen():
    d, f = _fitted()
    _, lpd = ss.predict(d, f)
    lpd_int = ss.predict_integrated(d, f, np.zeros(d.L, bool))
    assert np.allclose(lpd, lpd_int, atol=1e-10)


def test_integrated_matches_monte_carlo():
    """For each variant touching unseen positions, compare the quadrature density with a Monte
    Carlo average over beta ~ N(0, tau^2) at the unseen positions and z ~ Bernoulli(q)."""
    d, f = _fitted(seed=5)
    unseen = np.zeros(d.L, bool)
    unseen[:8] = True
    f.q = np.where(unseen, f.pi, f.q)
    f.beta = np.where(unseen, 0.0, f.beta)
    f.tau2 = 1.3   # make the integral matter regardless of the fitted value
    idx = np.where(unseen[d.pos[:, 0]] | ((d.pos[:, 1] >= 0) & unseen[np.maximum(d.pos[:, 1], 0)]))[0][:40]
    sub = d.subset(idx)
    lpd_int = ss.predict_integrated(sub, f, unseen)

    rng = np.random.default_rng(0)
    b0, b1, c, alpha = ss._unpack(f.theta)
    M = 200_000
    for i in range(len(idx)):
        a, b = sub.pos[i]
        phi = np.full(M, alpha * sub.S[i])
        for p in (a, b):
            if p < 0:
                continue
            z = rng.random(M) < f.q[p]
            eff = rng.normal(0, np.sqrt(f.tau2), M) if unseen[p] else np.full(M, f.beta[p])
            phi += z * eff
        mu = ss.h_fun(phi, b0, b1, c)
        dens = np.exp(-0.5 * (sub.y[i] - mu) ** 2 / f.sigma2) / np.sqrt(2 * np.pi * f.sigma2)
        assert np.log(dens.mean()) == pytest.approx(lpd_int[i], abs=0.02)


def test_integration_cannot_change_ensemble_only():
    d, f = _fitted(mode="ensemble_only", seed=6)
    unseen = np.zeros(d.L, bool)
    unseen[:10] = True
    _, lpd = ss.predict(d, f)
    assert np.allclose(lpd, ss.predict_integrated(d, f, unseen), atol=1e-10)
