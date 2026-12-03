#!/usr/bin/env python3
"""Approach 3's independent check: do the learned energy corrections agree better with chemical
probing than Turner 2004 does? (APPROACHES.md Approach 3; PREREG Amendment 9.)

APPROACHES.md states the support condition for Approach 3 as "learned theta improves held-out-family
prediction *and* agreement with independent probing data". The first half failed decisively
(log 15.4: the learned corrections lose to their own switch-off). The second half has never been
run, and it separates two very different explanations of that failure:

  - theta improves probing agreement as well -> the energy model genuinely got better at structure,
    and structure is simply not what limits fitness ranking. The failure is about the readout from
    ensemble to function, not about the energetics.
  - theta makes probing agreement worse too -> the corrections are fitting something specific to
    mutational-scan data (assay idiosyncrasies, the readout, the subsample) rather than physics.

Data: RNAGym's `secondary_structure_prediction` split of the RMDB / Ribonanza probing compendium,
which shares no sequences and no measurement type with the fitness assays. Per nucleotide, chemical
reactivity is high where the nucleotide is unpaired, so the comparison is between measured
reactivity and the model's P(nucleotide unpaired) -- a posterior marginal of the Boltzmann ensemble,
exactly the quantity the base-pair probability identity gives us.

DMS reacts mainly at unpaired A and C, 2A3 at all four bases, so DMS sequences are scored at A/C
positions only. Agreement is Spearman per sequence; the test is paired across sequences, because
the two models see identical data.

  python scripts/probing_check.py --n-seq 3000 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from foldfit.models import energetics as en  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 562
_P = None


def _init(theta, gamma):
    global _P
    _P = (theta, gamma)


def punpaired(seq: str, theta: np.ndarray) -> np.ndarray:
    """P(nucleotide unpaired) under E_Turner + theta . f, from base-pair probabilities."""
    unp_m, pair_m = en.feature_maps(seq)
    up = theta[:4] @ unp_m
    bp = np.tensordot(theta[4:], pair_m, axes=1)
    _, P = en._fold(seq, up, bp, need_bpp=True)
    return np.clip(1.0 - P.sum(0) - P.sum(1), 0.0, 1.0)


def _work(args):
    seq, react, is_dms = args
    theta, _ = _P
    keep = np.isfinite(react)
    if is_dms:                                    # DMS probes unpaired A and C
        keep &= np.isin(list(seq), ["A", "C"])
    if keep.sum() < 10:
        return None
    out = {}
    for name, th in (("learned", theta), ("turner", np.zeros(en.K))):
        pu = punpaired(seq, th)
        out[name] = float(stats.spearmanr(pu[keep], react[keep]).correlation)
    out["n_pos"] = int(keep.sum())
    return out


def parse_reactivity(v) -> np.ndarray:
    """The field is a bracketed comma-separated list, but not JSON: it contains bare `nan` and
    tokens like `0.` with no digits after the point, both of which json.loads rejects and float()
    accepts."""
    if isinstance(v, np.ndarray):
        return v.astype(float)
    if isinstance(v, (list, tuple)):
        return np.array(v, dtype=float)
    return np.array([float(t) if t.strip() else np.nan
                     for t in str(v).strip().lstrip("[").rstrip("]").split(",")], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seq", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--config", default="configs/energetics.json")
    ap.add_argument("--min-snr", type=float, default=2.0)
    ap.add_argument("--max-len", type=int, default=200)
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    theta = np.array(cfg["params"][:en.K])
    gamma = float(cfg["params"][en.K])
    print(f"theta {dict(zip(en.FEATURES, theta.round(2)))}  (gamma {gamma:.2f} is not used here: "
          f"probing constrains the ensemble, not the functional state)", flush=True)

    d = pd.read_parquet(ROOT / "data/raw/rnagym_2d/secondary_structure_prediction/RMDB_s40_test.parquet")
    print(f"{len(d):,} probing measurements; chemicals {d.chemical.nunique()}, "
          f"modifiers {sorted(d.modifier.dropna().unique())[:6]}", flush=True)
    d = d[(d.SNR >= a.min_snr) & (d.sequence.str.len() <= a.max_len)]
    d = d[d.modifier.isin(["DMS", "2A3"])]
    print(f"{len(d):,} after SNR >= {a.min_snr}, length <= {a.max_len}, DMS/2A3", flush=True)
    d = d.sample(min(a.n_seq, len(d)), random_state=SEED)

    jobs, meta = [], []
    for _, r in d.iterrows():
        react = parse_reactivity(r.reactivity)
        if len(react) != len(r.sequence):
            react = react[:len(r.sequence)] if len(react) > len(r.sequence) else np.r_[
                react, np.full(len(r.sequence) - len(react), np.nan)]
        jobs.append((r.sequence, react, r.modifier == "DMS"))
        meta.append(dict(seqID=r.seqID, modifier=r.modifier, SNR=r.SNR, n=len(r.sequence)))
    with Pool(a.workers, initializer=_init, initargs=(theta, gamma)) as pool:
        res = pool.map(_work, jobs, chunksize=8)
    rows = [{**m, **x} for m, x in zip(meta, res) if x is not None]
    R = pd.DataFrame(rows)
    R["diff"] = R.learned - R.turner
    R.to_csv(ROOT / "results/probing_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n=== {len(R)} sequences scored (of {len(jobs)}) ===")
    for mod, g in R.groupby("modifier"):
        w = stats.wilcoxon(g["diff"]).pvalue if len(g) > 10 else np.nan
        print(f"  {mod}: n {len(g):5d}  learned {g.learned.mean():+.4f}  turner {g.turner.mean():+.4f}"
              f"  diff {g['diff'].mean():+.4f}  wins {(g['diff'] > 0).mean():.1%}  Wilcoxon p {w:.3g}")
    w = stats.wilcoxon(R["diff"])
    rng = np.random.default_rng(SEED)
    bs = [R["diff"].sample(len(R), replace=True, random_state=int(rng.integers(1e9))).mean()
          for _ in range(5000)]
    lo, hi = np.quantile(bs, [0.025, 0.975])
    print(f"\n=== PRIMARY: Spearman(P(unpaired), reactivity), learned minus Turner ===")
    print(f"  mean difference {R['diff'].mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
          f"better on {(R['diff'] > 0).mean():.1%} of sequences  Wilcoxon p {w.pvalue:.3g}")
    verdict = ("the learned corrections agree BETTER with probing" if lo > 0 else
               "the learned corrections agree WORSE with probing" if hi < 0 else
               "no resolved difference in probing agreement")
    print(f"  -> {verdict}")
    print("-> results/probing_check.csv")


if __name__ == "__main__":
    main()
