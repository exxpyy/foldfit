"""Spearman with bootstrap CIs and permutation p-values, partial Spearman, AUROC."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & ~np.isnan(x)
    x = np.where(np.isneginf(x), -1e300, x)  # -inf (structurally incompatible) ranks last
    if ok.sum() < 3 or np.std(x[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


def bootstrap_ci(x, y, n_boot=1000, seed=562, alpha=0.05):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    vals = [spearman(x[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.nanquantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def permutation_p(x, y, n_perm=1000, seed=562):
    """Two-sided p-value of Spearman under shuffled scores."""
    rng = np.random.default_rng(seed)
    obs = abs(spearman(x, y))
    y = np.asarray(y)
    null = np.array([abs(spearman(x, rng.permutation(y))) for _ in range(n_perm)])
    return float((1 + (null >= obs).sum()) / (1 + n_perm))


def partial_spearman(x, y, z) -> float:
    """Spearman of x and y controlling for z (columns), via residuals of rank-transformed variables."""
    x = np.where(np.isneginf(x), -1e300, np.asarray(x, float))
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(c) for c in np.atleast_2d(np.asarray(z, float).T)])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    ex, ey = res(rx), res(ry)
    return float(np.corrcoef(ex, ey)[0, 1])


def auroc(score, label) -> float:
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.sum() == 0 or (~label).sum() == 0:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - label.sum() * (label.sum() + 1) / 2) / (label.sum() * (~label).sum()))


def rint(y) -> np.ndarray:
    """Rank-based inverse-normal transform (Blom offsets), ties averaged."""
    from scipy.stats import norm
    r = rankdata(y)
    return norm.ppf((r - 0.375) / (len(y) + 0.25))
