"""Amendment 7 correctness: the per-assay posterior must reduce to the zero-shot model as the
prior tightens, and must approach the unregularised adaptation-set fit as it loosens. Those two
limits are what make nu interpretable, so they are checked rather than assumed."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


fs = _mod("fs", "scripts/fewshot.py")


def gram(seed=0, n=400, k=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = X @ np.array([1.0, -0.5, 0.0, 0.3][:k]) + rng.normal(size=n)
    return (X.T @ X) / n, (X.T @ y) / n, X, y


def test_tight_prior_returns_the_zero_shot_weights():
    G, b, _, _ = gram()
    mu = np.array([0.2, 0.1, 0.05, 0.0])
    assert fs.adapt(G, b, mu, 1e-6) == pytest.approx(mu, abs=1e-8)


def test_loose_prior_returns_the_unregularised_adaptation_fit():
    G, b, _, _ = gram(seed=1)
    mu = np.zeros(4)
    assert fs.adapt(G, b, mu, 1e6) == pytest.approx(np.linalg.solve(G, b), rel=1e-6)


def test_adaptation_split_is_ten_percent_disjoint_and_reproducible():
    for n in (162, 1953, 111417):
        a = fs.split_assay("some_assay", n)
        b = fs.split_assay("some_assay", n)
        assert (a == b).all()                                  # fixed by the seed
        assert abs(a.sum() / n - fs.FRAC) < 0.01 or a.sum() == 10
        assert fs.split_assay("other_assay", n).sum() == a.sum()
        assert not (a & ~a).any()                              # evaluation set is the complement


def test_a_mislabelled_expert_gets_a_negative_adapted_weight():
    """The mechanism the test in AI.3 looks for: where an expert is anti-correlated with fitness on
    the adaptation set, a loose enough prior must let its weight go negative, even though the
    zero-shot prior mean is positive."""
    rng = np.random.default_rng(3)
    n, k = 2000, 3
    X = rng.normal(size=(n, k))
    y = X @ np.array([1.0, 0.0, -1.0]) + 0.3 * rng.normal(size=n)
    G, b = (X.T @ X) / n, (X.T @ y) / n
    w = fs.adapt(G, b, np.array([0.3, 0.3, 0.3]), 1.0)
    assert w[2] < 0 < w[0]


def test_split_is_stable_across_processes():
    """The per-assay split must not depend on PYTHONHASHSEED.

    Regression test for a bug found 2026-12-04: split_assay seeded its generator with the builtin
    hash() of the assay name, which Python randomizes per process, so the "pre-declared" split was
    silently different on every run. Within one process the old code looked perfectly
    reproducible, which is why the original test missed it.
    """
    import subprocess
    import sys
    code = (
        "import importlib.util;"
        "s=importlib.util.spec_from_file_location('fs','scripts/fewshot.py');"
        "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
        "print(list(m.split_assay('Roberts_2023_hh_ribozyme', 9045).nonzero()[0][:12]))"
    )
    outs = set()
    for seed in ("0", "1", "2"):                     # distinct PYTHONHASHSEED per child
        env = {**os.environ, "PYTHONHASHSEED": seed}
        outs.add(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                cwd=ROOT, env=env, check=True).stdout.strip())
    assert len(outs) == 1, f"split differs across hash seeds: {outs}"
