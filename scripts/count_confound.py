#!/usr/bin/env python3
"""How much of each model's RNAGym score is just counting mutations?

99.4% of the ncRNA variants in RNAGym are multi-mutants (the leaderboard README says so), and
within a library the number of substitutions is itself strongly predictive of fitness: more
mutations, less function. Any score that falls as mutations accumulate therefore earns
correlation without saying anything about *which* mutations matter.

For each assay and each score we report

  raw          Spearman(score, fitness)                        what the leaderboard measures
  partial      Spearman(score, fitness | mutation count)       signal beyond counting
  rho_count    Spearman(score, -count)                         how much the score is a counter
  rho_cy       Spearman(-count, fitness)                       how countable the assay is

Partial correlations are computed on ranks, residualising both variables on the rank of the
mutation count, which is the rank analogue of a partial Pearson correlation.

Writes results/count_confound.csv.

Usage: python scripts/count_confound.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["Ribozyme", "tRNA", "Aptamer"]
SCORES = ["bhatt", "overlap", "soft_0.5", "soft_1.0", "soft_2.0", "S3", "S1", "S4",
          "cm", "lm_evo2", "lm_RNAErnie", "lm_NT", "lm_evo1.5", "lm_evo1", "lm_GenSLM"]


def partial_spearman(x, y, z) -> float:
    """Spearman(x, y) controlling for z, by residualising ranks."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 10:
        return np.nan
    X, Y, Z = (stats.rankdata(v[ok]) for v in (x, y, z))
    if len(np.unique(Z)) < 2:
        return stats.spearmanr(X, Y).correlation
    A = np.c_[np.ones(len(Z)), Z]
    rx = X - A @ np.linalg.lstsq(A, X, rcond=None)[0]
    ry = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    return stats.spearmanr(rx, ry).correlation


def main() -> None:
    ref_mtime = (ROOT / "src/foldfit/physics.py").stat().st_mtime
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    rows = []
    for _, r in reg.iterrows():
        p = ROOT / f"data/processed/scores/{r.assay_id}.parquet"
        if not p.exists() or p.stat().st_mtime <= ref_mtime:
            continue
        d = pd.read_parquet(p)
        cm = ROOT / f"data/processed/cm_scores/{r.assay_id}.parquet"
        if cm.exists():
            d = d.merge(pd.read_parquet(cm), on="mutant", how="left")
        d = d.replace([np.inf, -np.inf], np.nan)
        y = d["y"].to_numpy(float)
        cnt = -d["n_mut"].to_numpy(float)       # oriented higher = fitter
        base = {"assay_id": r.assay_id, "rna_type": r.rna_type, "split": r.split,
                "n": len(d), "max_mut": int(d.n_mut.max()),
                "rho_cy": stats.spearmanr(cnt, y, nan_policy="omit").correlation}
        for s in SCORES:
            if s not in d.columns:
                continue
            v = d[s].to_numpy(float)
            if np.isfinite(v).sum() < 10:
                continue
            rows.append({**base, "score": s,
                         "raw": stats.spearmanr(v, y, nan_policy="omit").correlation,
                         "partial": partial_spearman(v, y, cnt),
                         "rho_count": stats.spearmanr(v, cnt, nan_policy="omit").correlation})
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "results/count_confound.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"{D.assay_id.nunique()} assays\n")

    def macro(sub, col):
        tm = [sub[sub.rna_type == t][col].mean() for t in TYPES]
        tm = [v for v in tm if pd.notna(v)]
        return np.mean(tm) if tm else np.nan

    agg = []
    for s, sub in D.groupby("score"):
        agg.append({"score": s, "n_assays": len(sub),
                    "macro_raw": macro(sub, "raw"),
                    "macro_partial": macro(sub, "partial"),
                    "drop": macro(sub, "raw") - macro(sub, "partial"),
                    "mean_rho_count": sub.rho_count.mean()})
    A = pd.DataFrame(agg).sort_values("macro_partial", ascending=False)
    print("=== macro over type means: raw vs controlling for mutation count ===")
    print(A.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    multi = D[D.max_mut >= 3]
    if len(multi):
        print(f"\n=== multi-mutant libraries only (max mutations >= 3, "
              f"{multi.assay_id.nunique()} assays) ===")
        a2 = []
        for s, sub in multi.groupby("score"):
            a2.append({"score": s, "raw": sub.raw.mean(), "partial": sub.partial.mean(),
                       "drop": sub.raw.mean() - sub.partial.mean(),
                       "rho_count": sub.rho_count.mean()})
        print(pd.DataFrame(a2).sort_values("partial", ascending=False)
              .to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print("\n-> results/count_confound.csv")


if __name__ == "__main__":
    main()
