#!/usr/bin/env python3
"""Approach 1 proper: hierarchical Bayesian product of experts, selected and fitted out of fold
(PREREG Amendment 6, section AA).

Amendment 6's first form made a hard choice among 510 candidate expert subsets using 15 family
groups, and the variance of that choice destroyed the two-assay Aptamer type (-0.065). This model
makes no hard choice. All eight experts always enter; a Gaussian prior decides how much each one
counts, and RNA-type deviations are shrunk toward the global weights, so a type with almost no
training data falls back to the global model instead of to a model chosen on other types.

    y_z,ai = sum_k (mu_k + delta_{c(a),k}) x_ai,k + noise,
    mu_k ~ N(0, tau^2),  delta_{c,k} ~ N(0, lambda^2),

y rank-inverse-normal transformed within an assay, each variant weighted 1/n_a so every assay
counts equally (the leaderboard metric's weighting), a missing expert contributing its prior mean
of zero. MAP = ridge-penalised least squares; lambda is chosen in an inner leave-one-family-group-out
loop, tau = 1 fixed as in `scripts/combine_experts.py`. Posterior mean prediction, ranked.

**Speed.** The normal equations are additive over assays: with per-assay G_a = X_a' W_a X_a and
b_a = X_a' W_a y_a, every fold's 32 x 32 system is a sum of the G_a it contains. So the 840 fits of
the nested loop cost a few milliseconds in total instead of half an hour, exactly, not approximately.
`tests/test_hier_leaderboard.py` checks the assembled fit against `ce.fit_hier` on the full data.

Usage:
  python scripts/hier_leaderboard.py --split dev --workers 21
  python scripts/hier_leaderboard.py --split all --workers 28
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("ce", ROOT / "scripts/combine_experts.py")
ce = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ce)
_s = importlib.util.spec_from_file_location("lb", ROOT / "scripts/leaderboard.py")
lb = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lb)

POOL = lb.POOL
TYPES = ce.TYPES
LAMS = [0.01, 0.03, 0.1, 0.3, 1.0]
TAU = 1.0            # inherited default; --tune-tau chooses it out of fold instead
TAUS = [0.3, 1.0, 3.0]
SEED, B = 562, 5000


PATTERNS = ["cm", "no_cm"]        # which evidence an assay actually has


def pattern_of(d: pd.DataFrame, experts=POOL) -> str:
    """Whether this assay has a covariance-model score at all (13 of 31 have no Rfam family)."""
    return "cm" if d["cm"].notna().mean() > 0.5 else "no_cm"


def grams(A: pd.DataFrame, experts=POOL) -> dict:
    """Per-assay Gram matrices of the weighted design, plus what is needed to predict."""
    out = {}
    for assay, idx in A.groupby("assay").indices.items():
        d = A.iloc[idx]
        X = np.nan_to_num(ce.X_of(d, experts))
        y = d.y_z.to_numpy(float)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        w = 1.0 / max(len(y), 1)                      # every assay contributes weight 1 in total
        out[assay] = dict(G=w * (X.T @ X), b=w * (X.T @ y), n=len(y),
                          rna_type=d.rna_type.iloc[0], fam=d.fam.iloc[0],
                          pattern=pattern_of(d, experts) if "cm" in d else "cm")
    return out


def blocks_of(g: dict, use_pattern: bool) -> list[int]:
    """Which design blocks this assay loads: global, its RNA type, and its availability pattern."""
    b = [0, 1 + TYPES.index(g["rna_type"])]
    if use_pattern:
        b.append(1 + len(TYPES) + PATTERNS.index(g["pattern"]))
    return b


def fit(G: dict, assays, lam: float, experts=POOL, lam_pat: float | None = None,
        tau: float = TAU) -> np.ndarray:
    """MAP weights [mu, delta_type..., delta_pattern...] assembled from per-assay Grams.

    `lam_pat` adds deviations indexed by which experts the assay HAS. Without it, the relative
    weights of the present experts are estimated on a mixture of two different regression problems:
    on the 18 assays with an Rfam covariance model that expert carries the largest weight and
    absorbs signal the others would otherwise explain, while on the 13 without one (both aptamers
    and the three worst ribozymes among them) it contributes nothing. Conditioning the weights on
    the observed evidence set is the standard remedy; `lam_pat` controls how far the two patterns
    are allowed to differ, and is chosen out of fold like `lam`.
    """
    k = len(experts)
    use_pattern = lam_pat is not None
    nb = 1 + len(TYPES) + (len(PATTERNS) if use_pattern else 0)
    M = np.zeros((k * nb, k * nb))
    v = np.zeros(k * nb)
    for a in assays:
        g = G[a]
        for i in blocks_of(g, use_pattern):
            v[i * k:(i + 1) * k] += g["b"]
            for j in blocks_of(g, use_pattern):
                M[i * k:(i + 1) * k, j * k:(j + 1) * k] += g["G"]
    pen = np.r_[np.full(k, 1 / tau ** 2), np.full(k * len(TYPES), 1 / lam ** 2)]
    if use_pattern:
        pen = np.r_[pen, np.full(k * len(PATTERNS), 1 / lam_pat ** 2)]
    return np.linalg.solve(M + np.diag(pen), v)


def weights_for(theta: np.ndarray, g: dict, experts=POOL, use_pattern: bool = False) -> np.ndarray:
    k = len(experts)
    return sum(theta[i * k:(i + 1) * k] for i in blocks_of(g, use_pattern))


def predict(A: pd.DataFrame, theta: np.ndarray, experts=POOL, g: dict | None = None,
            use_pattern: bool = False) -> np.ndarray:
    if g is None:
        return ce.hier_predict(A, theta, experts)
    return np.nan_to_num(ce.X_of(A, experts)) @ weights_for(theta, g, experts, use_pattern)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "dev"])
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--pattern-blocks", action="store_true",
                    help="condition the weights on which experts the assay has (Amendment 6 AD)")
    ap.add_argument("--tag", default=None, help="suffix for the output files")
    ap.add_argument("--tune-tau", action="store_true",
                    help="choose the global-weight prior width out of fold too (Amendment 6 AE)")
    a = ap.parse_args()
    tag = a.tag or ("_pat" if a.pattern_blocks else "") + ("_tau" if a.tune_tau else "")
    A = ce.load(a.split, POOL)
    A["fam"] = A["fam"].astype(str)
    meta = A.groupby("assay").agg(rna_type=("rna_type", "first"), fam=("fam", "first"),
                                  split=("split", "first"), n=("y", "size"))
    print(f"{len(meta)} assays, {meta.fam.nunique()} family groups, {len(A):,} variants; "
          f"pool {POOL}", flush=True)
    G = grams(A)
    groups = sorted(meta.fam.unique())

    rows, picks = [], []
    for g in groups:
        tr = [x for x in meta.index if G[x]["fam"] != g]
        te = [x for x in meta.index if G[x]["fam"] == g]
        best = None
        grid = [(l, p, t) for l in LAMS for p in (LAMS if a.pattern_blocks else [None])
                for t in (TAUS if a.tune_tau else [TAU])]
        for lam, lam_pat, tau in grid:                      # inner leave-one-family-group-out for lambda
            inner = []
            for h in sorted({G[x]["fam"] for x in tr}):
                itr = [x for x in tr if G[x]["fam"] != h]
                th = fit(G, itr, lam, POOL, lam_pat, tau)
                for x in [x for x in tr if G[x]["fam"] == h]:
                    d = A[A.assay == x]
                    inner.append(dict(rna_type=G[x]["rna_type"],
                                      rho=ce.spearman(predict(d, th, POOL, G[x], a.pattern_blocks),
                                                      d.y.to_numpy(float))))
            m = lb.macro_of(pd.DataFrame(inner), "rho")
            if best is None or m > best[1]:
                best = ((lam, lam_pat, tau), m)
        lam, lam_pat, tau = best[0]
        th = fit(G, tr, lam, POOL, lam_pat, tau)
        for x in te:
            d = A[A.assay == x]
            p = predict(d, th, POOL, G[x], a.pattern_blocks)
            rows.append(dict(assay=x, rna_type=G[x]["rna_type"], fam=g,
                             split=meta.loc[x, "split"],
                             rho=ce.spearman(p, d.y.to_numpy(float)),
                             rho_p=ce.partial(p, d.y.to_numpy(float), -d.n_mut.to_numpy(float))))
        w = {f"{t}|{q}": dict(zip(POOL, np.round(weights_for(
                th, dict(rna_type=t, pattern=q), POOL, a.pattern_blocks), 3)))
             for t in TYPES for q in (PATTERNS if a.pattern_blocks else ["cm"])}
        picks.append(dict(fam=g, lam=lam, lam_pat=lam_pat, tau=tau, inner_macro=float(best[1]), weights=w))
        print(f"  {g:34s} lambda {lam:<5} lam_pat {str(lam_pat):<5} "
              f"tau {tau:<4} inner macro {best[1]: .4f}", flush=True)

    O = pd.DataFrame(rows)
    O.to_csv(ROOT / f"results/hier_oof_{a.split}{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== OUT-OF-FOLD per assay ===")
    print(O.sort_values("assay").to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    print("\n=== macro over type means ===")
    print(pd.DataFrame([dict(model="hierarchical PoE, nested out-of-fold" + (", pattern-conditional" if a.pattern_blocks else ""),
                             **{t: O[O.rna_type == t].rho.mean() for t in TYPES},
                             macro=lb.macro_of(O, "rho"),
                             macro_count_controlled=lb.macro_of(O, "rho_p"),
                             n_assays=O.assay.nunique())]).to_string(
        index=False, float_format=lambda v: f"{v: .4f}"))

    # comparators from the candidate table of the subset model (same assays, same metric)
    T = pd.read_csv(ROOT / f"results/leaderboard_candidates_{a.split}.csv")
    refs = {"poe_equal (Amendment 4 trio)": ("bhatt,cm,lm_RNAErnie", "equal"),
            "full pool, equal": (",".join(POOL), "equal"),
            "bhatt alone": ("bhatt", "equal"),
            "Evo 2 (7B) alone": ("lm_evo2", "equal"),
            "RNA-ERNIE alone": ("lm_RNAErnie", "equal")}
    print("\n=== difference from each comparator: family-group cluster bootstrap "
          f"({B} resamples, seed {SEED}) ===")
    rng = np.random.default_rng(SEED)
    oofm = O.set_index("assay")
    for name, (sub, sch) in refs.items():
        d = T[(T.subset == sub) & (T.scheme == sch)].set_index("assay")
        common = oofm.index.intersection(d.index)
        diff = pd.DataFrame(dict(rna_type=oofm.loc[common, "rna_type"], fam=oofm.loc[common, "fam"],
                                 d=oofm.loc[common, "rho"] - d.loc[common, "rho"]))
        obs = lb.macro_of(oofm.loc[common], "rho") - lb.macro_of(
            d.loc[common].assign(rna_type=oofm.loc[common, "rna_type"]), "rho")
        ug = diff.fam.unique()
        bs = []
        for _ in range(B):
            r = pd.concat([diff[diff.fam == x] for x in rng.choice(ug, len(ug))])
            tm = [r[r.rna_type == t].d.mean() for t in TYPES]
            bs.append(np.mean([v for v in tm if pd.notna(v)]))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        print(f"  {name:30s} {obs:+.4f}  [{lo:+.4f}, {hi:+.4f}]  wins "
              f"{int((diff.d > 0).sum())}/{len(diff)}  Wilcoxon p {stats.wilcoxon(diff.d).pvalue:.4f}"
              f"  {'excludes 0' if lo > 0 or hi < 0 else ''}")

    if a.split == "all":
        lbp = pd.read_csv(ROOT / "data/raw/leaderboard_signed_3ncRNA.csv")
        ours = pd.DataFrame([dict(model="FOLD-FIT hierarchical PoE (out-of-fold)" + (", pattern-conditional" if a.pattern_blocks else ""),
                                  **{t: O[O.rna_type == t].rho.mean() for t in TYPES},
                                  macro_3ncRNA=lb.macro_of(O, "rho"))])
        print("\n=== all 31 assays beside the published RNAGym leaderboard (v0.1.1) ===")
        print(pd.concat([ours, lbp]).sort_values("macro_3ncRNA", ascending=False).to_string(
            index=False, float_format=lambda v: f"{v: .4f}"))

    (ROOT / f"results/hier_picks_{a.split}{tag}.json").write_text(
        json.dumps(dict(pool=POOL, lams=LAMS, tau=TAU, pattern_blocks=a.pattern_blocks, picks=picks), indent=1, default=float))
    print(f"\n-> results/hier_oof_{a.split}{tag}.csv, hier_picks_{a.split}.json")


if __name__ == "__main__":
    main()
