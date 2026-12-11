#!/usr/bin/env python3
"""External replication of Aim 1 on assays outside RNAGym (PREREG Amendment 20).

Every result in this project lives on RNAGym. NABench releases nine ribozyme mutational scans that
are absent from our 31 assays: Rachapun_2022_L*, 35 nt, a median of two substitutions from a wild
type that is itself in the library. They are the first data the model has never been exposed to.

Nothing is fitted. `bhatt` has no free parameters, so this is the frozen Foundation score of
section 12 applied to new data, against the same two switch-offs it was registered against there,
plus the mutation-count baseline that sections 34-35 showed is the comparison that matters.

  python scripts/external_nabench.py --workers 16
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import RNA  # noqa: E402
from scipy import stats  # noqa: E402

from foldfit.physics import ensemble_overlap, pair_marginals, rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/nabench"
SEED, B = 562, 20000
_WT = None


def _init(wt):
    global _WT
    fc = RNA.fold_compound(wt)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    P, unp = pair_marginals(fc, len(wt))
    _WT = (P, unp, -g / rt(), mfe)


def _work(seq):
    P_wt, unp_wt, logz_wt, mfe_wt = _WT
    fc = RNA.fold_compound(seq)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    P, unp = pair_marginals(fc, len(seq))
    ov, bh = ensemble_overlap(P, unp, P_wt, unp_wt)
    return bh, ov, (-g / rt()) - logz_wt, -(mfe - mfe_wt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    meta = pd.read_csv(DATA / "metadata.csv").set_index("DMS_ID")
    out = ROOT / "data/processed/scores_nabench"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(str(DATA / "Rachapun_2022_*.csv"))):
        assay = Path(f).stem
        cache = out / f"{assay}.parquet"
        if cache.exists():
            d = pd.read_parquet(cache)
        else:
            src = pd.read_csv(f)
            src["y"] = pd.to_numeric(src.DMS_score, errors="coerce")
            src = src[np.isfinite(src.y)].reset_index(drop=True)
            seqs = src.sequence.astype(str).str.upper().str.replace("T", "U", regex=False)
            wt = str(meta.loc[assay, "RAW_CONSTRUCT_SEQ"]).upper().replace("T", "U")
            assert all(len(s) == len(wt) for s in seqs[:200]), assay
            with Pool(a.workers, initializer=_init, initargs=(wt,)) as pool:
                res = pool.map(_work, seqs.tolist(), chunksize=64)
            d = pd.DataFrame(res, columns=["bhatt", "overlap", "S1", "S4"]).assign(
                y=src.y.values,
                n_mut=[sum(c1 != c2 for c1, c2 in zip(s, wt)) for s in seqs])
            d.to_parquet(cache, index=False)
        sp = lambda c: float(stats.spearmanr(d[c], d.y).correlation)
        # count-controlled partial, the project's co-primary
        from foldfit.evaluate import partial_spearman
        rows.append(dict(assay=assay, n=len(d), median_nmut=float(d.n_mut.median()),
                         bhatt=sp("bhatt"), overlap=sp("overlap"), S1=sp("S1"), S4=sp("S4"),
                         count=float(stats.spearmanr(-d.n_mut, d.y).correlation),
                         bhatt_cc=partial_spearman(d.bhatt.to_numpy(float),
                                                   d.y.to_numpy(float),
                                                   -d.n_mut.to_numpy(float))))
        print(f"  {assay:34s} n={len(d):6,d}  bhatt {rows[-1]['bhatt']:+.3f}  "
              f"S1 {rows[-1]['S1']:+.3f}  S4 {rows[-1]['S4']:+.3f}  "
              f"count {rows[-1]['count']:+.3f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "results/external_nabench.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== nine NABench ribozyme assays, none seen before ===")
    print(R.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    rng = np.random.default_rng(SEED)
    print("\n=== PREREG Amendment 20 CS: bhatt against its registered switch-offs ===")
    for comp, lab in [("S1", "bhatt - S1 (stability)"), ("S4", "bhatt - S4 (MFE)"),
                      ("count", "bhatt - mutation count")]:
        d = (R.bhatt - R[comp]).to_numpy()
        bs = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(B)]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        print(f"  {lab:26s} {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"wins {int((d > 0).sum())}/{len(d)}  "
              f"{'EXCLUDES 0' if lo > 0 or hi < 0 else 'includes 0'}")
    print(f"\n  mean bhatt {R.bhatt.mean():+.4f}   count-controlled {R.bhatt_cc.mean():+.4f}")
    print(f"  for reference, RNAGym ribozyme mean (26 assays): bhatt +0.1724")
    print("-> results/external_nabench.csv")


if __name__ == "__main__":
    main()
