#!/usr/bin/env python3
"""Evaluate our scores under RNAGym's *official* leaderboard metric.

Replicates the aggregation in the RNAGym repo so our numbers can sit next to
the published leaderboard without caveats.

Official metric (leaderboard v0.1.1, `leaderboard/fitness/README.md`):
  1. per assay: signed Spearman between the score and DMS fitness, over all
     variants with a non-missing score (WT rows dropped);
  2. per RNA type: the unweighted MEAN over that type's assays;
  3. macro: the unweighted mean of the three type means
     (Ribozyme n=26, tRNA n=3, Aptamer n=2).

Note the macro weights each type equally, so the 3 tRNA assays carry a third
of the total weight.

Two conventions from `fitness/performance_fitness.py` that matter:
  - the older v0.1 metric used abs(Spearman); v0.1.1 is signed. We report
    signed as primary and abs only for comparison with v0.1-era numbers.
  - scores are oriented so that higher = predicted fitter, before correlating.

Usage:
  python scripts/rnagym_leaderboard_eval.py --split dev
  python scripts/rnagym_leaderboard_eval.py --split all   # HELD-OUT: one shot only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/processed/assay_registry.csv"
SCORES_DIR = ROOT / "data/processed/scores"
LEADERBOARD = ROOT / "data/raw/leaderboard_signed_3ncRNA.csv"

TYPES = ["Ribozyme", "tRNA", "Aptamer"]

# Our physics scores, already oriented higher = fitter in compute_scores.py.
OUR_SCORES = ["S1", "S2", "S3", "S4", "S2_struct", "soft_0.5", "soft_1.0", "soft_2.0"]
# Published per-variant language-model scores shipped by RNAGym.
# Validated 2026-11-29: recomputing the tRNA type mean from these cached per-variant scores
# reproduces the published leaderboard to 4 decimals for evo2, RNAErnie, NT, evo1.5, evo1 and
# GenSLM. RNA-FM and RiNALMo do NOT match, and the leaderboard README says exactly those two
# were rescored for v0.1.1 (the old RiNALMo scores looked the mutant base up in an RNA-form
# sequence against a DNA alphabet; the old RNA-FM scores used one unmasked WT pass instead of
# the masked-marginal convention). Our cached copies are the superseded scoring, so they are
# excluded from comparisons by default.
LM_SCORES = [
    "lm_evo2",
    "lm_evo1.5",
    "lm_evo1",
    "lm_RNAErnie",
    "lm_NT",
    "lm_GenSLM",
]
LM_STALE = ["lm_RNA-FM", "lm_rinalmo"]
OTHER = ["pssm"]


def per_assay_spearman(df: pd.DataFrame, score_col: str) -> float:
    """Signed Spearman for one assay, following RNAGym's dropna convention."""
    if score_col not in df.columns:
        return np.nan
    sub = df[["y", score_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 3 or sub[score_col].nunique() < 2:
        return np.nan
    return stats.spearmanr(sub["y"], sub[score_col]).correlation


def collect(split: str, score_cols: list[str]) -> pd.DataFrame:
    reg = pd.read_csv(REGISTRY)
    if split != "all":
        reg = reg[reg["split"] == split]
    rows = []
    for _, r in reg.iterrows():
        path = SCORES_DIR / f"{r['assay_id']}.parquet"
        if not path.exists():
            rows.append({"assay_id": r["assay_id"], "rna_type": r["rna_type"],
                         "missing": True})
            continue
        df = pd.read_parquet(path)
        row = {"assay_id": r["assay_id"], "rna_type": r["rna_type"],
               "n": len(df), "missing": False}
        for c in score_cols:
            row[c] = per_assay_spearman(df, c)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(per_assay: pd.DataFrame, score_cols: list[str],
              signed: bool = True) -> pd.DataFrame:
    """Type means then macro, exactly as the leaderboard does it."""
    out = []
    for c in score_cols:
        vals = per_assay[c] if signed else per_assay[c].abs()
        tmp = per_assay.assign(_v=vals)
        type_means = {}
        for t in TYPES:
            sub = tmp[tmp["rna_type"] == t]["_v"].dropna()
            type_means[t] = sub.mean() if len(sub) else np.nan
        present = [v for v in type_means.values() if not np.isnan(v)]
        out.append({
            "score": c,
            **{t: type_means[t] for t in TYPES},
            "macro_3ncRNA": np.mean(present) if present else np.nan,
            "n_assays": int(tmp[c].notna().sum()),
        })
    return pd.DataFrame(out).sort_values("macro_3ncRNA", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "held-out", "all"])
    ap.add_argument("--abs", action="store_true",
                    help="also report the retired v0.1 abs(Spearman) metric")
    ap.add_argument("--out", default=None)
    ap.add_argument("--include-stale", action="store_true",
                    help="also score RNA-FM and RiNALMo, whose cached scores predate the "
                         "v0.1.1 rescoring and do not reproduce the published values")
    args = ap.parse_args()

    if args.split != "dev":
        print(f"!! {args.split}: this touches held-out assays. "
              "PREREG must be amended and models frozen first.\n")

    score_cols = OUR_SCORES + LM_SCORES + OTHER + (LM_STALE if args.include_stale else [])
    per_assay = collect(args.split, score_cols)
    missing = per_assay[per_assay["missing"]]
    if len(missing):
        print(f"Missing score files for {len(missing)} assays: "
              f"{', '.join(missing['assay_id'])}\n")
    per_assay = per_assay[~per_assay["missing"]]

    agg = aggregate(per_assay, score_cols, signed=True)
    print(f"=== RNAGym official metric (signed Spearman, macro over type means) "
          f"| split={args.split} | {len(per_assay)} assays ===")
    print(f"assays by type: "
          f"{per_assay['rna_type'].value_counts().to_dict()}\n")
    print(agg.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    if args.abs:
        print("\n=== retired v0.1 metric, abs(Spearman) ===")
        print(aggregate(per_assay, score_cols, signed=False)
              .to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    if LEADERBOARD.exists():
        lb = pd.read_csv(LEADERBOARD)
        print("\n=== published leaderboard (all 31 assays) for reference ===")
        print(lb.head(6).to_string(index=False,
                                   float_format=lambda v: f"{v: .4f}"))
        if args.split != "all":
            print("\nNOT directly comparable: the published rows use all 31 "
                  "assays; this run uses the "
                  f"{len(per_assay)} {args.split} assays.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        per_assay.to_csv(args.out, index=False)
        print(f"\nper-assay values -> {args.out}")


if __name__ == "__main__":
    main()
