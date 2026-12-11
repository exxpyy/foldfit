"""Amendment 6 AA correctness: assembling the hierarchical MAP from per-assay Gram matrices gives
exactly the same weights as the reference fit on the full design matrix.

The fast path exists only because the normal equations are additive over assays; if that algebra is
wrong, every out-of-fold number from it is wrong, so it is checked against the reference
implementation in scripts/combine_experts.py rather than assumed."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ce = _mod("ce", "scripts/combine_experts.py")
hl = _mod("hl", "scripts/hier_leaderboard.py")

EXPERTS = ["e1", "e2", "e3"]


def fake(seed=0, n_assays=7):
    """A table in the shape scripts/combine_experts.py expects, with uneven assay sizes and a
    missing expert on some assays (the real `cm` is missing on 13 of 31)."""
    rng = np.random.default_rng(seed)
    types = ["Ribozyme", "tRNA", "Aptamer"]
    frames = []
    for i in range(n_assays):
        n = int(rng.integers(40, 400))
        t = types[i % len(types)]
        d = pd.DataFrame({e + "_z": rng.normal(size=n) for e in EXPERTS})
        if i % 3 == 0:
            d["e3_z"] = np.nan                       # this assay has no third expert
        d["y_z"] = d.e1_z * 0.6 + rng.normal(size=n)
        d["assay"] = f"a{i}"
        d["rna_type"] = t
        d["fam"] = f"f{i // 2}"
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("lam", [0.03, 0.3, 1.0])
def test_gram_assembly_matches_reference_fit(lam):
    A = fake()
    ref = ce.fit_hier(A, lam, EXPERTS, tau=hl.TAU)
    G = hl.grams(A, EXPERTS)
    got = hl.fit(G, sorted(G), lam, EXPERTS)
    assert got == pytest.approx(ref, rel=1e-8, abs=1e-10)


def test_each_assay_carries_equal_weight():
    """A big assay must not dominate: the design is weighted 1/n_a, so duplicating one assay's rows
    leaves the fit unchanged."""
    A = fake(seed=3)
    G = hl.grams(A, EXPERTS)
    base = hl.fit(G, sorted(G), 0.3, EXPERTS)
    big = pd.concat([A, A[A.assay == "a1"]], ignore_index=True)
    got = hl.fit(hl.grams(big, EXPERTS), sorted(G), 0.3, EXPERTS)
    assert got == pytest.approx(base, rel=1e-6, abs=1e-8)


def test_type_deviation_shrinks_to_global_as_lambda_goes_to_zero():
    A = fake(seed=1)
    G = hl.grams(A, EXPERTS)
    th = hl.fit(G, sorted(G), 1e-4, EXPERTS)
    k = len(EXPERTS)
    assert np.abs(th[k:]).max() < 1e-3
    for t in ce.TYPES:                                # every type then uses the global weights
        assert ce.hier_weights(th, t, EXPERTS) == pytest.approx(th[:k], abs=1e-3)


def dense_reference(A, lam, lam_pat, experts, tau):
    """The same MAP fit written out as one design matrix, for checking the Gram assembly."""
    k = len(experts)
    Xs, ys, ws, types, pats = [], [], [], [], []
    for assay, d in A.groupby("assay"):
        X = np.nan_to_num(ce.X_of(d, experts))
        y = d.y_z.to_numpy(float)
        ok = np.isfinite(y)
        Xs.append(X[ok])
        ys.append(y[ok])
        ws.append(np.full(ok.sum(), 1.0 / max(ok.sum(), 1)))
        types.append(np.full(ok.sum(), d.rna_type.iloc[0]))
        pats.append(np.full(ok.sum(), hl.pattern_of(d, experts) if "cm" in d else "cm"))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    w = np.concatenate(ws)
    T = np.concatenate(types)
    P = np.concatenate(pats)
    cols = [X] + [X * (T == t)[:, None] for t in ce.TYPES]
    if lam_pat is not None:
        cols += [X * (P == q)[:, None] for q in hl.PATTERNS]
    Z = np.hstack(cols)
    pen = np.r_[np.full(k, 1 / tau ** 2), np.full(k * len(ce.TYPES), 1 / lam ** 2)]
    if lam_pat is not None:
        pen = np.r_[pen, np.full(k * len(hl.PATTERNS), 1 / lam_pat ** 2)]
    Zw = Z * np.sqrt(w)[:, None]
    return np.linalg.solve(Zw.T @ Zw + np.diag(pen), Zw.T @ (y * np.sqrt(w)))


def fake_with_cm(seed=0, n_assays=8):
    """Like `fake`, but the third expert is named cm and is absent for some assays, as in the real
    data where 13 of 31 assays have no Rfam covariance model."""
    A = fake(seed, n_assays).rename(columns={"e3_z": "cm_z"})
    A["cm"] = np.where(A.cm_z.notna(), 1.0, np.nan)
    return A


@pytest.mark.parametrize("lam,lam_pat", [(0.03, 0.03), (0.3, 0.01), (1.0, 1.0)])
def test_pattern_blocks_match_dense_reference(lam, lam_pat):
    A = fake_with_cm()
    experts = ["e1", "e2", "cm"]
    got = hl.fit(hl.grams(A, experts), sorted(A.assay.unique()), lam, experts, lam_pat)
    want = dense_reference(A, lam, lam_pat, experts, hl.TAU)
    assert got == pytest.approx(want, rel=1e-8, abs=1e-10)


def test_without_pattern_blocks_is_unchanged():
    """The registered Amendment 6 AA fit must still be reproduced exactly when the new option is
    off, so the published 0.2444 stays reproducible from this code."""
    A = fake_with_cm(seed=5)
    experts = ["e1", "e2", "cm"]
    G = hl.grams(A, experts)
    got = hl.fit(G, sorted(G), 0.1, experts)
    assert got == pytest.approx(ce.fit_hier(A, 0.1, experts, tau=hl.TAU), rel=1e-8, abs=1e-10)
    assert len(got) == len(experts) * (1 + len(ce.TYPES))
