#!/usr/bin/env python3
"""Probabilistic combination of folding-ensemble and language-model evidence.

Model. Each score is treated as evidence about whether a variant retains function. Within an
assay we put every score and the measured fitness on a common scale with the rank-based inverse
normal transform, z = Phi^-1((rank - 1/2)/n), so that assays with different readouts and units
become comparable and a Gaussian likelihood is reasonable. Then

    y_i ~ Normal( sum_k w_k z_ik , sigma^2 )

fit by maximum likelihood (equivalently, MAP with a Gaussian prior w ~ N(0, tau^2 I), which is
ridge). Under conditional independence of the evidence sources this is the log-odds addition of
naive Bayes; the fitted w_k relax that by down-weighting correlated or miscalibrated sources.

Each assay is weighted equally in the fit (variant weights 1/n_assay), matching the leaderboard
metric, which averages over assays and then over RNA types rather than over variants.

Nothing here is fit on held-out families. The reported development performance is
leave-one-family-group-out: weights are fit on all other dev groups and applied to the held-out
group, so the numbers are not in-sample. The frozen weights written at the end are fit on all
development assays and are what a held-out run must use unchanged.

Usage:
  python scripts/combine_scores.py                      # dev, leave-one-group-out
  python scripts/combine_scores.py --freeze configs/combo_weights.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/processed/assay_registry.csv"
SCORES_DIR = ROOT / "data/processed/scores"
TYPES = ["Ribozyme", "tRNA", "Aptamer"]

PHYSICS = ["soft_0.5", "soft_1.0", "soft_2.0", "S3", "overlap", "bhatt", "S1", "S4"]
LMS = ["lm_evo2", "lm_RNAErnie", "lm_NT", "lm_RNA-FM", "lm_rinalmo", "lm_evo1.5"]
COUNT = ["n_mut_z"]

FEATURE_SETS = {
    "physics_only": PHYSICS,
    "lm_only": LMS,
    "physics+lm": PHYSICS + LMS,
    "physics+lm+count": PHYSICS + LMS + COUNT,
    "lm+count": LMS + COUNT,
}


def inv_normal(x: np.ndarray) -> np.ndarray:
    """Rank-based inverse normal transform; NaNs stay NaN."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return out
    r = stats.rankdata(x[ok])
    out[ok] = stats.norm.ppf((r - 0.5) / len(r))
    return out


def load_dev(split: str = "dev") -> tuple[pd.DataFrame, pd.DataFrame]:
    reg = pd.read_csv(REGISTRY)
    reg = reg if split == "all" else reg[reg.split == split]
    frames = []
    for _, r in reg.iterrows():
        p = SCORES_DIR / f"{r['assay_id']}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        d["assay_id"] = r["assay_id"]
        d["rna_type"] = r["rna_type"]
        d["family_group"] = r["family_group"]
        d["n_mut_z"] = -d["n_mut"].astype(float)  # higher = fitter, like every other score
        frames.append(d)
    return pd.concat(frames, ignore_index=True), reg


def normalise(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Inverse-normal transform of y and of every feature, within each assay."""
    df = df.copy()
    for col in ["y"] + feats:
        if col not in df.columns:
            df[col] = np.nan
        df[col + "__z"] = (df.groupby("assay_id")[col]
                             .transform(lambda s: inv_normal(s.values)))
    return df


def fit_weights(df: pd.DataFrame, feats: list[str], ridge: float = 1.0
                ) -> tuple[np.ndarray, float]:
    """MAP estimate of w under a Gaussian likelihood and a Gaussian prior (ridge).

    Assays are weighted equally: each variant carries weight 1/n_assay.
    """
    cols = [f + "__z" for f in feats]
    sub = df.dropna(subset=cols + ["y__z"])
    if sub.empty:
        return np.zeros(len(feats)), np.nan
    X = sub[cols].to_numpy()
    yv = sub["y__z"].to_numpy()
    w_assay = 1.0 / sub.groupby("assay_id")["y__z"].transform("size").to_numpy()
    sw = np.sqrt(w_assay)
    Xw, yw = X * sw[:, None], yv * sw
    A = Xw.T @ Xw + ridge * np.eye(X.shape[1])
    w = np.linalg.solve(A, Xw.T @ yw)
    resid = yw - Xw @ w
    sigma2 = float(resid @ resid / sw.sum())
    return w, sigma2


def apply_weights(df: pd.DataFrame, feats: list[str], w: np.ndarray) -> np.ndarray:
    cols = [f + "__z" for f in feats]
    X = df[cols].to_numpy()
    X = np.where(np.isfinite(X), X, 0.0)  # a missing source contributes its prior mean
    return X @ w


def macro(per_assay: pd.DataFrame, col: str = "rho") -> tuple[float, dict]:
    means = {}
    for t in TYPES:
        v = per_assay[per_assay.rna_type == t][col].dropna()
        means[t] = v.mean() if len(v) else np.nan
    present = [v for v in means.values() if not np.isnan(v)]
    return (float(np.mean(present)) if present else np.nan), means


def loo_group_eval(df: pd.DataFrame, feats: list[str], ridge: float) -> pd.DataFrame:
    """Leave-one-family-group-out: fit on the other groups, score the held-out group."""
    rows = []
    for g in sorted(df.family_group.unique()):
        tr, te = df[df.family_group != g], df[df.family_group == g]
        w, _ = fit_weights(tr, feats, ridge)
        pred = apply_weights(te, feats, w)
        te = te.assign(_pred=pred)
        for assay, sub in te.groupby("assay_id"):
            s = sub[["y", "_pred"]].replace([np.inf, -np.inf], np.nan).dropna()
            rho = (stats.spearmanr(s["y"], s["_pred"]).correlation
                   if len(s) > 2 and s["_pred"].nunique() > 1 else np.nan)
            rows.append({"assay_id": assay, "family_group": g,
                         "rna_type": sub.rna_type.iloc[0], "n": len(s), "rho": rho})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--freeze", default=None, help="write final weights to this JSON")
    args = ap.parse_args()

    raw, reg = load_dev(args.split)
    allf = sorted({f for fs in FEATURE_SETS.values() for f in fs})
    missing = [f for f in allf if f not in raw.columns]
    if missing:
        print(f"note: not in score files yet, treated as missing: {missing}\n")
    df = normalise(raw, allf)
    print(f"{df.assay_id.nunique()} assays, {len(df):,} variants, "
          f"{df.family_group.nunique()} family groups\n")

    results = []
    for name, feats in FEATURE_SETS.items():
        feats = [f for f in feats if f in raw.columns]
        if not feats:
            continue
        pa = loo_group_eval(df, feats, args.ridge)
        m, tm = macro(pa)
        results.append({"model": name, **tm, "macro_3ncRNA": m, "n_feat": len(feats)})

    # single scores, for reference, under the same metric
    for s in allf:
        if s not in raw.columns:
            continue
        rows = []
        for assay, sub in df.groupby("assay_id"):
            t = sub[["y", s]].replace([np.inf, -np.inf], np.nan).dropna()
            rho = (stats.spearmanr(t["y"], t[s]).correlation
                   if len(t) > 2 and t[s].nunique() > 1 else np.nan)
            rows.append({"assay_id": assay, "rna_type": sub.rna_type.iloc[0], "rho": rho})
        m, tm = macro(pd.DataFrame(rows))
        results.append({"model": f"[single] {s}", **tm, "macro_3ncRNA": m, "n_feat": 1})

    out = pd.DataFrame(results).sort_values("macro_3ncRNA", ascending=False)
    print("=== RNAGym official metric (signed Spearman, macro over type means) ===")
    print("combination rows are leave-one-family-group-out, so not in-sample\n")
    print(out.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    lb = ROOT / "data/raw/leaderboard_signed_3ncRNA.csv"
    if lb.exists():
        print("\n=== published leaderboard, all 31 assays ===")
        print(pd.read_csv(lb).head(4).to_string(index=False,
                                                float_format=lambda v: f"{v: .4f}"))

    if args.freeze:
        feats = [f for f in FEATURE_SETS["physics+lm"] if f in raw.columns]
        w, sigma2 = fit_weights(df, feats, args.ridge)
        payload = {"features": feats, "weights": w.tolist(), "sigma2": sigma2,
                   "ridge": args.ridge, "fit_on": args.split,
                   "n_assays": int(df.assay_id.nunique())}
        Path(args.freeze).parent.mkdir(parents=True, exist_ok=True)
        Path(args.freeze).write_text(json.dumps(payload, indent=2))
        print(f"\nfrozen weights -> {args.freeze}")
        for f, wt in zip(feats, w):
            print(f"  {f:14s} {wt: .4f}")


if __name__ == "__main__":
    main()
