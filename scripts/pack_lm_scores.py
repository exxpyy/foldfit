#!/usr/bin/env python3
"""Pack the published per-variant language-model scores for our 31 assays into one small file.

RNAGym's `model_predictions` download is 1.4 GB because it covers all 70 assays and every model
as CSV. We use 8 model columns on 31 ncRNA assays, which is a few tens of MB as parquet. Packing
them once means a machine that only needs to recompute folding does not have to re-download the
whole archive.

The packed file is byte-for-byte the same numbers the loader would have read; nothing is
recomputed or rescored here.

Writes data/processed/lm_scores/<assay>.parquet, which `foldfit.data.load_lm_scores` prefers
when present.

Usage: python scripts/pack_lm_scores.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/lm_scores"


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from foldfit.data import load_lm_scores

    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for _, r in reg.iterrows():
        d = load_lm_scores(r.assay_id)
        if d is None or d.empty:
            print(f"  -- {r.assay_id}: no LM scores found")
            continue
        for c in d.columns:
            if c != "mutant":
                d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
        p = OUT / f"{r.assay_id}.parquet"
        d.to_parquet(p, index=False, compression="zstd")
        total += p.stat().st_size
        print(f"  {r.assay_id:32s} {len(d):>7d} variants  "
              f"{len(d.columns)-1} models  {p.stat().st_size/1e6:6.2f} MB")
    print(f"\npacked -> {OUT}  ({total/1e6:.1f} MB total)")


if __name__ == "__main__":
    main()
