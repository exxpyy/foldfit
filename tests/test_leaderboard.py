"""Amendment 6 correctness: the covariance-form one-factor EM agrees with the data-form EM already
used in scripts/combine_experts.py, and both recover the true a_k/psi_k on simulated data
(PROJECT.md: parameters are recovered on simulated data; EM is checked, not assumed)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ce = _mod("ce", "scripts/combine_experts.py")
lb = _mod("lb", "scripts/leaderboard.py")


def simulate(n=40000, a=(1.0, 0.7, 0.4), psi=(0.3, 0.6, 1.2), seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=n)
    a, psi = np.array(a), np.array(psi)
    X = f[:, None] * a[None, :] + rng.normal(size=(n, len(a))) * np.sqrt(psi)[None, :]
    return X, a / psi


def cosine(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


@pytest.mark.parametrize("seed", [0, 1])
def test_cov_form_matches_data_form_and_truth(seed):
    X, truth = simulate(seed=seed)
    w_cov = lb.fa_from_cov(np.cov(X, rowvar=False))
    w_dat = ce.fa_weights(X)
    # the weights are identified only up to a positive scale (f's sign/scale is arbitrary)
    assert cosine(w_cov, truth) == pytest.approx(1.0, abs=1e-3)
    assert cosine(w_cov, w_dat) == pytest.approx(1.0, abs=1e-3)
    assert (w_cov > 0).all()


def test_cov_form_downweights_a_pure_noise_expert():
    """An expert that is pure noise (a_k = 0) must get a weight near zero: this is what the scheme
    is for -- an assay where the folding ensemble or the covariance model carries no signal."""
    X, _ = simulate(a=(1.0, 1.0, 0.0), psi=(0.5, 0.5, 1.0), seed=2)
    w = lb.fa_from_cov(np.cov(X, rowvar=False))
    assert abs(w[2]) < 0.1 * max(w[0], w[1])


def test_anticorrelated_expert_gets_zero_weight_not_a_negative_one():
    """The sign ambiguity of the latent factor must not hand a nearly uncorrelated expert a large
    negative weight: that made the product of experts divide by a negative total weight and return
    NaN (found on Janzen_2022_fam22 while building Amendment 6). Non-negative loadings fix it."""
    X, _ = simulate(a=(1.0, 1.0, -0.8), psi=(0.4, 0.4, 0.4), seed=3)
    w = lb.fa_from_cov(np.cov(X, rowvar=False))
    assert (w >= 0).all()
    assert w.sum() > 0
    p = ce.poe(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]), w)
    assert np.isfinite(p).all()


def test_poe_drops_a_missing_expert():
    Z = np.array([[1.0, 2.0, np.nan], [0.0, -1.0, np.nan]])
    got = ce.poe(Z, np.array([1.0, 1.0, 1.0]))
    assert got == pytest.approx([1.5, -0.5])
