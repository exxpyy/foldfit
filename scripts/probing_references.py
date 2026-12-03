#!/usr/bin/env python3
"""Probing-derived reference structures and an experimental check of the current references.

Planned cluster work, item 1 (results/log.md, 2026-11-30). Development assays only.

For each dev assay whose WT appears in RNAGym's RMDB probing compilation (see
scripts/probing_coverage.py):

1. Records. Take the probing rows whose sequence shares >= 90% of the WT's 12-mers and that
   have SNR >= 1. Use the rows that contain the exact WT. If none do and the rows form a
   mutate-and-map library (equal length, each differing from the consensus at one site), use
   only the unmutated construct (the consensus).
2. Map reactivities onto WT coordinates through exact-match blocks (>= 8 nt). Average over the
   records, set negative values to 0, and leave positions with no data as missing. SHAPE
   reagents (1M7, 2A3, NMIA, 1M6, NAI) are used at every nucleotide. DMS is used at A and C
   only, since it barely modifies G or U at neutral pH. If an assay has both kinds, SHAPE wins.
3. s_probe = MFE of the WT under Deigan pseudo-energies,
   dG(i) = 1.8 ln(r_i + 1) - 0.6 kcal/mol (ViennaRNA sc_add_SHAPE_deigan). It is a WT-only
   reference, and it is never re-derived per variant.
4. Validation, which does not use s_probe. How well do the current reference (registry s*) and
   the WT's unconstrained MFE and ensemble explain the measured reactivity?
     AUROC(reactivity, unpaired in s)   for s = s*, s_MFE   (and s_probe, which is circular)
     Spearman(reactivity, P_unpaired)   for the WT Boltzmann ensemble
   Plus pairwise structure agreement (base-pair F1, per-nucleotide pairing-state agreement), and
   log10 P(s)/P(s_MFE) under the unconstrained Turner model, as in reference_quality.py.

Outputs
  data/processed/probing/reactivity_<assay>.csv     per-position WT reactivity
  data/processed/probing/probe_references.csv       s*, s_MFE, s_probe and the records used
  results/probing_references.csv                    validation metrics, one row per assay
Usage
  python scripts/probing_references.py [--m 1.8] [--b -0.6]
"""
from __future__ import annotations

import argparse
import difflib
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import RNA
from scipy import stats

from foldfit.data import load_assay, registry
from foldfit.evaluate import auroc
from foldfit.physics import RT, pair_marginals
from foldfit.structures import db_to_pairs

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/rnagym_2d/secondary_structure_prediction"
OUT = ROOT / "data/processed/probing"
SHAPE = {"1M7", "2A3", "NMIA", "1M6", "NAI"}
K = 12


def kmers(s):
    return {s[i:i + K] for i in range(len(s) - K + 1)}


def parse_vec(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.strip("[]").split(",")], dtype=float)


def wt_map(wt: str, rec: str, min_block: int = 8) -> dict[int, int]:
    """WT position -> record position, over exact-match blocks of at least min_block nt."""
    sm = difflib.SequenceMatcher(None, wt, rec, autojunk=False)
    m = {}
    for blk in sm.get_matching_blocks():
        if blk.size >= min_block:
            for t in range(blk.size):
                m[blk.a + t] = blk.b + t
    return m


def pair_f1(a: str, b: str) -> float:
    pa, pb = set(db_to_pairs(a)), set(db_to_pairs(b))
    if not pa and not pb:
        return 1.0
    tp = len(pa & pb)
    return 2 * tp / (len(pa) + len(pb)) if (pa or pb) else float("nan")


def state_agreement(a: str, b: str) -> float:
    def partner(db):
        p = [-1] * len(db)
        for i, j in db_to_pairs(db):
            p[i], p[j] = j, i
        return p
    pa, pb = partner(a), partner(b)
    return float(np.mean([x == y for x, y in zip(pa, pb)]))


def unpaired_mask(db: str) -> np.ndarray:
    m = np.ones(len(db), bool)
    for i, j in db_to_pairs(db):
        m[i] = m[j] = False
    return m


def cross_boundary(rec: str, v: np.ndarray, window: set, m: float, b: float) -> float:
    """Fold the whole probed construct with its own reactivities; return the fraction of the WT
    window's nucleotides that pair with a partner outside the window. A high value means the
    probing data reflect a context the WT-only folding never sees (e.g. a stem strand missing
    from the WT), so validation on that assay is unreliable."""
    data = [float(x) if np.isfinite(x) else -999.0 for x in v[:len(rec)]]
    data += [-999.0] * (len(rec) - len(data))
    fc = RNA.fold_compound(rec)
    fc.sc_add_SHAPE_deigan([0.0] + [max(x, 0.0) if x != -999.0 else x for x in data], m, b)
    s, _ = fc.mfe()
    out = sum(1 for i, j in db_to_pairs(s) for p, q in ((i, j), (j, i)) if p in window and q not in window)
    return out / len(window)


def block_bootstrap_diff(r, lab_a, lab_b, block=10, n_boot=2000, seed=562):
    """95% CI of AUROC(r, lab_a) - AUROC(r, lab_b) by a moving-block bootstrap over positions.
    Neighbouring nucleotides share helices, so resampling single positions would understate
    the variance."""
    rng = np.random.default_rng(seed)
    n = len(r)
    starts = np.arange(max(1, n - block + 1))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, min(s + block, n))
                              for s in rng.choice(starts, size=int(np.ceil(n / block)))])[:n]
        a_, b_ = lab_a[idx], lab_b[idx]
        if a_.all() or (~a_).all() or b_.all() or (~b_).all():
            continue
        diffs.append(auroc(r[idx], a_) - auroc(r[idx], b_))
    return tuple(float(q) for q in np.quantile(diffs, [0.025, 0.975]))


def select_records(cand: pd.DataFrame, wt: str) -> tuple[pd.DataFrame, str]:
    exact = cand[cand.sequence.str.contains(wt, regex=False)]
    if len(exact):
        return exact, "records containing the exact WT"
    if cand.sequence.str.len().nunique() == 1 and len(cand) > 2:
        cons = "".join(Counter(c).most_common(1)[0][0] for c in zip(*cand.sequence))
        nd = cand.sequence.map(lambda s: sum(x != y for x, y in zip(s, cons)))
        if (nd <= 1).all() and (nd == 0).any():
            return cand[nd == 0], "unmutated construct of a mutate-and-map library"
    return cand, "all near-identical records"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=float, default=1.8)
    ap.add_argument("--b", type=float, default=-0.6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    reg = registry()
    dev = reg.index[reg.split == "dev"].tolist()
    wts = {x: load_assay(x)[1] for x in dev}

    # Pass 1: sequences only, to find candidate rows without loading every reactivity string.
    meta = []
    for split in ["train", "test"]:
        t = pq.read_table(RAW / f"RMDB_s40_{split}.parquet", columns=["seqID", "sequence"]).to_pandas()
        t["file"] = split
        meta.append(t)
    meta = pd.concat(meta, ignore_index=True)
    meta["sequence"] = meta.sequence.str.upper().str.replace("T", "U")

    wanted = {}
    for x, wt in wts.items():
        kw = kmers(wt)
        probe = [wt[i:i + K] for i in range(0, len(wt) - K + 1, max(1, (len(wt) - K) // 6))]
        c = meta[meta.sequence.str.contains("|".join(probe), regex=True)]
        c = c[c.sequence.map(lambda s: len(kw & kmers(s)) / len(kw)) >= 0.9]
        if len(c):
            wanted[x] = c

    # Pass 2: full rows for the candidates only.
    full = []
    for split in ["train", "test"]:
        ids = sorted({i for c in wanted.values() for i in c.seqID[c.file == split]})
        if ids:
            full.append(pq.read_table(RAW / f"RMDB_s40_{split}.parquet",
                                      filters=[("seqID", "in", ids)]).to_pandas())
    full = pd.concat(full, ignore_index=True)
    full["sequence"] = full.sequence.str.upper().str.replace("T", "U")

    ref_rows, val_rows = [], []
    for x, c in wanted.items():
        wt, n = wts[x], len(wts[x])
        cand = full[full.seqID.isin(c.seqID) & (full.SNR >= 1.0)]
        if cand.empty:
            print(f"{x}: no candidate with SNR >= 1, skipped")
            continue
        mods = set(cand.modifier)
        kind = "SHAPE" if mods & SHAPE else "DMS" if "DMS" in mods else None
        if kind is None:
            print(f"{x}: modifiers {mods} not handled, skipped")
            continue
        cand = cand[cand.modifier.isin(SHAPE if kind == "SHAPE" else {"DMS"})]
        recs, rule = select_records(cand, wt)

        prof = np.full((len(recs), n), np.nan)
        cross = []
        for r, (_, row) in enumerate(recs.iterrows()):
            v = parse_vec(row.reactivity)
            mp = wt_map(wt, row.sequence)
            for i, j in mp.items():
                if j < len(v):
                    prof[r, i] = v[j]
            cross.append(cross_boundary(row.sequence, v, set(mp.values()), a.m, a.b))
        with np.errstate(all="ignore"):
            react = np.nanmean(prof, axis=0)  # all-NaN columns warn; they stay missing
        react = np.where(np.isfinite(react), np.clip(react, 0, None), np.nan)
        if kind == "DMS":
            react[[ch not in "AC" for ch in wt]] = np.nan
        has = np.isfinite(react)

        pd.DataFrame({"pos": np.arange(1, n + 1), "nt": list(wt), "reactivity": react,
                      "n_records": np.isfinite(prof).sum(0)}).to_csv(OUT / f"reactivity_{x}.csv", index=False)

        fc = RNA.fold_compound(wt)
        s_mfe, e_mfe = fc.mfe()
        fc.exp_params_rescale(e_mfe)
        _, g_ens = fc.pf()
        _, unp = pair_marginals(fc, n)
        fcp = RNA.fold_compound(wt)
        fcp.sc_add_SHAPE_deigan([0.0] + [float(r) if np.isfinite(r) else -999.0 for r in react], a.m, a.b)
        s_probe, _ = fcp.mfe()
        s_ref = reg.loc[x, "ref_structure"]

        def log10_ratio(s):  # log10 P(s)/P(s_MFE) under the unconstrained model
            return -(fc.eval_structure(s) - e_mfe) / (RT * math.log(10))

        def struct_auc(s):
            return auroc(react[has], unpaired_mask(s)[has])

        lo, hi = block_bootstrap_diff(react[has], unpaired_mask(s_mfe)[has], unpaired_mask(s_ref)[has])

        ref_rows.append({"assay_id": x, "probe_kind": kind, "modifiers": ",".join(sorted(set(recs.modifier))),
                         "record_rule": rule, "n_records": len(recs), "records": ";".join(recs.seqID),
                         "temperature": ";".join(sorted(set(map(str, recs.temperature)))),
                         "ref_source": reg.loc[x, "ref_structure_source"],
                         "s_ref": s_ref, "s_mfe": s_mfe, "s_probe": s_probe})
        val_rows.append({
            "assay_id": x, "rna_type": reg.loc[x, "rna_type"], "length": n,
            "ref_src": "rfam" if str(reg.loc[x, "ref_structure_source"]).lower().startswith("rfam") else "mfe_fallback",
            "probe_kind": kind, "n_records": len(recs), "frac_positions_with_data": round(has.mean(), 3),
            "construct_cross_pairs": float(np.mean(cross)),
            "auroc_ref": struct_auc(s_ref), "auroc_mfe": struct_auc(s_mfe),
            "auroc_mfe_minus_ref_lo": lo, "auroc_mfe_minus_ref_hi": hi,
            "spearman_ensemble_unpaired": stats.spearmanr(react[has], unp[has]).statistic,
            "auroc_probe_circular": struct_auc(s_probe),
            "f1_probe_vs_ref": pair_f1(s_probe, s_ref), "f1_probe_vs_mfe": pair_f1(s_probe, s_mfe),
            "f1_ref_vs_mfe": pair_f1(s_ref, s_mfe),
            "agree_probe_vs_ref": state_agreement(s_probe, s_ref),
            "agree_probe_vs_mfe": state_agreement(s_probe, s_mfe),
            "log10_P_ref_over_mfe": log10_ratio(s_ref), "log10_P_probe_over_mfe": log10_ratio(s_probe),
        })

    pd.DataFrame(ref_rows).to_csv(OUT / "probe_references.csv", index=False)
    val = pd.DataFrame(val_rows)
    val.to_csv(ROOT / "results/probing_references.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(val.to_string(index=False))
    print("\nnote: Roberts_2023_tw and Kobori_2016_osa are windows of the same probed construct, "
          "so they are not independent." if {"Roberts_2023_tw_ribozyme", "Kobori_2016_osa_ribozyme"} <= set(val.assay_id) else "")


if __name__ == "__main__":
    main()
