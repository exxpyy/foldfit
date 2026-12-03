#!/usr/bin/env python3
"""Hierarchical probabilistic combination of folding, covariation and language-model evidence.

Why hierarchical. The right weighting is not the same for every RNA type: on ribozymes the
folding ensemble carries most of the signal and language models carry little, while on tRNA the
reverse holds. Fitting one pooled weight vector throws that away; fitting three independent ones
is hopeless when the development set has a single aptamer assay. A hierarchical prior is exactly
the compromise, and it is the standard Bayesian answer to "partially shared parameters".

Model. Within each assay, every score and the fitness are put on a common scale with the
rank-based inverse normal transform. Then for a variant i of RNA type t(i),

    y_i    ~ Normal( x_i' w_{t(i)} , sigma^2 )
    w_t     = w_0 + u_t
    u_t    ~ Normal(0, lambda^2 I)        type-specific deviation, shrunk toward the global fit
    w_0    ~ Normal(0, tau^2 I)           global weights

The MAP estimate is a single penalised least squares in the stacked parameter [w_0; u_1; u_2; u_3],
so it is closed form. lambda controls pooling: lambda -> 0 recovers one shared weight vector,
lambda -> infinity recovers independent per-type fits. It is chosen on development families only,
by the same leave-one-family-group-out loop used to report performance, so no type-specific
weight is ever fit on the assay it is scored on.

Assays are weighted equally (variant weight 1/n_assay), matching the leaderboard metric.

Evidence sources, all precomputed and none trained here:
  folding      ensemble Bhattacharyya / overlap / soft(gamma) / S3 / S1 / S4   (ViennaRNA)
  covariation  Rfam covariance-model log-odds                                  (Infernal)
  language     the published RNAGym per-variant scores                         (as shipped)

Usage:
  python scripts/combine_hier.py
  python scripts/combine_hier.py --freeze configs/combo_hier.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["Ribozyme", "tRNA", "Aptamer"]

FOLD = ["bhatt", "overlap", "soft_0.5", "soft_1.0", "soft_2.0", "S3", "S1", "S4"]
EVO = ["cm"]
LM = ["lm_evo2", "lm_RNAErnie", "lm_NT", "lm_evo1.5", "lm_evo1", "lm_GenSLM"]

SETS = {
    "fold": FOLD,
    "evo(CM)": EVO,
    "LM": LM,
    "evo+LM": EVO + LM,
    "fold+LM": FOLD + LM,
    "fold+evo": FOLD + EVO,
    "fold+evo+LM": FOLD + EVO + LM,
}


def rint(x) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    m = np.isfinite(x)
    if m.sum() < 2:
        return out
    out[m] = stats.norm.ppf((stats.rankdata(x[m]) - 0.5) / m.sum())
    return out


def load(only_rescored: bool = True) -> pd.DataFrame:
    ref_mtime = (ROOT / "src/foldfit/physics.py").stat().st_mtime
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").fillna({"rfam_family": ""})
    frames = []
    for _, r in reg[reg.split == "dev"].iterrows():
        p = ROOT / f"data/processed/scores/{r.assay_id}.parquet"
        if not p.exists():
            continue
        if only_rescored and p.stat().st_mtime <= ref_mtime:
            continue
        d = pd.read_parquet(p)
        cmp_ = ROOT / f"data/processed/cm_scores/{r.assay_id}.parquet"
        if cmp_.exists():
            d = d.merge(pd.read_parquet(cmp_), on="mutant", how="left")
        else:
            d["cm"] = np.nan
        d["assay"] = r.assay_id
        d["rna_type"] = r.rna_type
        d["fam"] = r.family_group
        frames.append(d)
    A = pd.concat(frames, ignore_index=True)
    for c in sorted(set(FOLD + EVO + LM)) + ["y"]:
        if c not in A.columns:
            A[c] = np.nan
        A[c + "_z"] = A.groupby("assay")[c].transform(lambda s: rint(s.values))
    return A


def design(df: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Stacked design [x | x*1(type=t) for each t] for the hierarchical parameterisation."""
    X = df[[f + "_z" for f in feats]].to_numpy()
    X = np.where(np.isfinite(X), X, 0.0)   # a missing source contributes its prior mean
    blocks = [X]
    for t in TYPES:
        blocks.append(X * (df["rna_type"].to_numpy() == t)[:, None])
    return np.hstack(blocks), X


def fit_hier(tr: pd.DataFrame, feats: list[str], lam: float, tau: float = 1.0) -> np.ndarray:
    Z, _ = design(tr, feats)
    y = tr["y_z"].to_numpy()
    ok = np.isfinite(y)
    Z, y, sub = Z[ok], y[ok], tr[ok]
    w = 1.0 / sub.groupby("assay")["y_z"].transform("size").to_numpy()
    sw = np.sqrt(w)
    Zw, yw = Z * sw[:, None], y * sw
    k = len(feats)
    pen = np.concatenate([np.full(k, 1.0 / tau ** 2),
                          np.full(k * len(TYPES), 1.0 / lam ** 2)])
    return np.linalg.solve(Zw.T @ Zw + np.diag(pen), Zw.T @ yw)


def predict(df: pd.DataFrame, feats: list[str], theta: np.ndarray) -> np.ndarray:
    Z, _ = design(df, feats)
    return Z @ theta


def macro(per_assay: pd.DataFrame, col: str = "rho") -> float:
    tm = [per_assay[per_assay.rna_type == t][col].mean() for t in TYPES]
    tm = [v for v in tm if pd.notna(v)]
    return float(np.mean(tm)) if tm else np.nan


def _score_split(tr, te, feats, lam):
    th = fit_hier(tr, feats, lam)
    te = te.assign(p=predict(te, feats, th))
    rows = []
    for a, sub in te.groupby("assay"):
        t = sub[["y", "p"]].replace([np.inf, -np.inf], np.nan).dropna()
        rho = (stats.spearmanr(t.y, t.p).correlation
               if len(t) > 2 and t.p.nunique() > 1 else np.nan)
        rows.append({"assay": a, "rna_type": sub.rna_type.iloc[0], "rho": rho})
    return rows


def loo(A: pd.DataFrame, feats: list[str], lams) -> tuple[pd.DataFrame, list[float]]:
    """Nested leave-one-family-group-out.

    lambda is chosen inside each training split by an inner leave-one-group-out over the
    remaining groups, never on the group being scored. Selecting it on the reported loop would
    leak the test group into a hyperparameter and inflate the result.
    """
    lams = [lams] if np.isscalar(lams) else list(lams)
    rows, chosen = [], []
    groups = list(A.fam.unique())
    for g in groups:
        tr, te = A[A.fam != g], A[A.fam == g]
        if len(lams) == 1:
            lam = lams[0]
        else:
            best = None
            inner = [h for h in groups if h != g]
            for lam_c in lams:
                sc = []
                for h in inner:
                    sc += _score_split(tr[tr.fam != h], tr[tr.fam == h], feats, lam_c)
                m = macro(pd.DataFrame(sc))
                if best is None or (pd.notna(m) and m > best[1]):
                    best = (lam_c, m)
            lam = best[0]
        chosen.append(lam)
        rows += _score_split(tr, te, feats, lam)
    return pd.DataFrame(rows), chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--lams", nargs="*", type=float,
                    default=[0.03, 0.1, 0.3, 1.0, 3.0])
    a = ap.parse_args()

    A = load()
    have_cm = A.groupby("assay")["cm"].apply(lambda s: s.notna().any())
    print(f"{A.assay.nunique()} dev assays, {len(A):,} variants, "
          f"{A.fam.nunique()} family groups; CM scores on {int(have_cm.sum())} assays")
    print(f"types: {A.groupby('assay').rna_type.first().value_counts().to_dict()}\n")

    rows = []
    for name, feats in SETS.items():
        r, chosen = loo(A, feats, a.lams)
        tm = {t: r[r.rna_type == t].rho.mean() for t in TYPES}
        rows.append({"features": name,
                     "lambda": float(np.median(chosen)), **tm, "macro": macro(r)})
        print(f"  {name:14s} macro {macro(r): .4f}  (lambda chosen per fold: "
              f"{sorted(set(chosen))})", flush=True)

    # single scores for reference, same metric
    per = []
    for a_, sub in A.groupby("assay"):
        row = {"assay": a_, "rna_type": sub.rna_type.iloc[0]}
        for s in sorted(set(FOLD + EVO + LM)):
            t = sub[["y", s]].replace([np.inf, -np.inf], np.nan).dropna()
            row[s] = (stats.spearmanr(t.y, t[s]).correlation
                      if len(t) > 2 and t[s].nunique() > 1 else np.nan)
        per.append(row)
    P = pd.DataFrame(per)
    for s in sorted(set(FOLD + EVO + LM)):
        tm = {t: P[P.rna_type == t][s].mean() for t in TYPES}
        vals = [v for v in tm.values() if pd.notna(v)]
        rows.append({"features": f"[single] {s}", "lambda": np.nan, **tm,
                     "macro": np.mean(vals) if vals else np.nan})

    out = pd.DataFrame(rows).sort_values("macro", ascending=False)
    pd.set_option("display.width", 220)
    print("=== RNAGym official metric; combinations are leave-one-family-group-out ===")
    print(out.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    lb = ROOT / "data/raw/leaderboard_signed_3ncRNA.csv"
    if lb.exists():
        print("\n=== published leaderboard (all 31 assays, not this subset) ===")
        print(pd.read_csv(lb).head(3).to_string(index=False,
                                                float_format=lambda v: f"{v: .4f}"))
    out.to_csv(ROOT / "results/combine_hier_dev.csv", index=False)
    print("\n-> results/combine_hier_dev.csv")

    if a.freeze:
        feats = SETS["fold+evo+LM"]
        best_lam = float(out[out.features == "fold+evo+LM"]["lambda"].iloc[0])
        th = fit_hier(A, feats, best_lam)
        Path(a.freeze).parent.mkdir(parents=True, exist_ok=True)
        Path(a.freeze).write_text(json.dumps(
            {"features": feats, "types": TYPES, "lambda": float(best_lam),
             "theta": th.tolist(), "n_assays": int(A.assay.nunique())}, indent=2))
        print(f"frozen -> {a.freeze}")


if __name__ == "__main__":
    main()
