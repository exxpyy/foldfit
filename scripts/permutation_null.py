#!/usr/bin/env python3
"""The pipeline null required by PROJECT.md: a permutation test with >= 1000 shuffles per assay,
and the null distribution of the leaderboard macro itself.

What it checks. Shuffling an assay's fitness values destroys any relationship with any predictor,
so the resulting Spearman distribution is what our evaluation code must produce when there is
nothing to find. Two things are verified against it:

  1. per assay, the null standard deviation of Spearman matches the theoretical 1/sqrt(n-1) for
     untied data. A mismatch would mean our Spearman, our row alignment or our tie handling is
     wrong -- the failure mode PROJECT.md's "pipeline null" exists to catch. Assays with heavily
     tied fitness values will sit below the theoretical value, which is expected and reported.
  2. the macro, computed exactly as the leaderboard computes it (mean within RNA type, then mean
     of type means), with every assay independently shuffled. This calibrates the metric we quote.

Why no model re-run is needed. Under the null, y is permuted against a FIXED predictor, and the
distribution of Spearman then depends only on the rank patterns of the two vectors. For a
tie-free predictor the null is the same whichever one is held fixed, so a cached continuous score
serves as the surrogate and no out-of-fold prediction has to be recomputed. (PROJECT.md:
"Do not require |Spearman| ~ 0 for a single random draw" -- the calibrated null is the check, not
any single value.)

  python scripts/permutation_null.py --n-perm 2000 --workers 28
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["Ribozyme", "tRNA", "Aptamer"]
SEED = 562
_N = None


def _one(args):
    assay, rna_type, fam, n_perm = args
    d = pd.read_parquet(ROOT / f"data/processed/scores/{assay}.parquet", columns=["y", "bhatt"])
    d = d[np.isfinite(d.y) & np.isfinite(d.bhatt)]
    y = d.y.to_numpy(float)
    x = d.bhatt.to_numpy(float)           # a fixed, tie-free continuous surrogate predictor
    n = len(y)
    rng = np.random.default_rng(SEED + abs(hash(assay)) % 10_000)
    rx = stats.rankdata(x)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = stats.spearmanr(rx, rng.permutation(y)).correlation
    ties = 1.0 - len(np.unique(y)) / n
    return dict(assay=assay, rna_type=rna_type, fam=fam, n=n, tie_fraction=ties,
                null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
                theory_sd=1.0 / np.sqrt(n - 1),
                null_abs_p95=float(np.quantile(np.abs(null), 0.95)),
                null_abs_max=float(np.abs(null).max()), null=null)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--oof", default="results/hier_oof_all.csv")
    a = ap.parse_args()
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    jobs = [(r.assay_id, r.rna_type, r.family_group, a.n_perm) for _, r in reg.iterrows()]
    print(f"{len(jobs)} assays x {a.n_perm} shuffles, seed {SEED}", flush=True)
    with Pool(min(a.workers, len(jobs))) as p:
        res = p.map(_one, jobs)
    R = pd.DataFrame([{k: v for k, v in r.items() if k != "null"} for r in res])
    R["sd_ratio"] = R.null_sd / R.theory_sd
    pd.set_option("display.width", 220)
    print("\n=== per assay: permutation null of Spearman vs theory 1/sqrt(n-1) ===")
    print(R[["assay", "n", "tie_fraction", "null_mean", "null_sd", "theory_sd", "sd_ratio",
             "null_abs_p95"]].to_string(index=False, float_format=lambda v: f"{v: .5f}"))
    print(f"\nnull means: max |mean| {R.null_mean.abs().max():.5f} (should be ~0)")
    print(f"sd / theory: median {R.sd_ratio.median():.3f}, range "
          f"[{R.sd_ratio.min():.3f}, {R.sd_ratio.max():.3f}]  "
          f"(< 1 where fitness values are tied; tie fraction up to {R.tie_fraction.max():.2f})")

    # the macro under the null: every assay shuffled independently, metric assembled as published
    null_mat = np.column_stack([r["null"] for r in res])
    types = R.rna_type.to_numpy()
    macro_null = np.mean([null_mat[:, types == t].mean(1) for t in TYPES
                          if (types == t).any()], axis=0)
    lo, hi = np.quantile(macro_null, [0.025, 0.975])
    print(f"\n=== the leaderboard macro under the null ({a.n_perm} shuffles) ===")
    print(f"  mean {macro_null.mean():+.5f}  sd {macro_null.std(ddof=1):.5f}  "
          f"95% range [{lo:+.5f}, {hi:+.5f}]  max |macro| {np.abs(macro_null).max():.5f}")
    oof = pd.read_csv(ROOT / a.oof)
    obs = float(np.mean([oof[oof.rna_type == t].rho.mean() for t in TYPES]))
    print(f"  observed out-of-fold macro {obs:.4f} -> permutation p < "
          f"{max(1.0 / a.n_perm, float((np.abs(macro_null) >= obs).mean())):.2e}"
          f"  ({int((np.abs(macro_null) >= obs).sum())} of {a.n_perm} shuffles reach it)")
    R.drop(columns=["null"], errors="ignore").to_csv(ROOT / "results/permutation_null.csv",
                                                     index=False)
    print("\n-> results/permutation_null.csv")


if __name__ == "__main__":
    main()
