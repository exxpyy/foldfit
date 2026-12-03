#!/usr/bin/env python3
"""Which assay wild types have chemical-probing data in RNAGym's RMDB compilation?

Planned cluster work, item 1, first step (results/log.md, 2026-11-30). Searches
data/raw/rnagym_2d/secondary_structure_prediction/RMDB_PDB.fasta, the union of the clean
in-vitro RMDB data and the PDB sequences, already trimmed to the probed region.

A record matches a WT by shared 12-mers: frac = (distinct WT 12-mers present in the record) /
(distinct WT 12-mers). frac = 1 with equal length is an exact match. A trimmed copy, or a point
mutant with a few k-mers broken, still scores high. Exact containment in either direction is
reported separately.

Output: results/probing_coverage.csv, one row per assay.
Usage:  python scripts/probing_coverage.py [--k 12] [--min-frac 0.5]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from foldfit.data import load_assay, registry

ROOT = Path(__file__).resolve().parents[1]
FASTA = ROOT / "data/raw/rnagym_2d/secondary_structure_prediction/RMDB_PDB.fasta"


def read_fasta(path):
    name, seq = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:], []
            elif line:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--min-frac", type=float, default=0.5)
    a = ap.parse_args()
    k = a.k

    reg = registry()
    wts = {}
    for assay in reg.index:
        _, wt = load_assay(assay)
        wts[assay] = wt.upper().replace("T", "U")

    kmer_to_wt = defaultdict(list)
    n_kmers = {}
    for assay, wt in wts.items():
        ks = {wt[i:i + k] for i in range(len(wt) - k + 1)}
        n_kmers[assay] = len(ks)
        for km in ks:
            kmer_to_wt[km].append(assay)

    hits = defaultdict(list)  # assay -> [(frac, rec_len, name, relation)]
    n_rec = 0
    for name, seq in read_fasta(FASTA):
        n_rec += 1
        seq = seq.upper().replace("T", "U")
        shared = defaultdict(set)
        for i in range(len(seq) - k + 1):
            for assay in kmer_to_wt.get(seq[i:i + k], ()):
                shared[assay].add(seq[i:i + k])
        for assay, ks in shared.items():
            frac = len(ks) / n_kmers[assay]
            if frac >= a.min_frac:
                wt = wts[assay]
                rel = ("exact" if seq == wt else "wt_in_record" if wt in seq
                       else "record_in_wt" if seq in wt else "")
                hits[assay].append((frac, len(seq), name, rel))

    rows = []
    for assay in reg.index:
        h = sorted(hits[assay], key=lambda t: (-t[0], abs(t[1] - len(wts[assay]))))
        rows.append({
            "assay_id": assay,
            "rna_type": reg.loc[assay, "rna_type"],
            "split": reg.loc[assay, "split"],
            "wt_len": len(wts[assay]),
            "n_records_frac>=0.9": sum(t[0] >= 0.9 for t in h),
            f"n_records_frac>={a.min_frac}": len(h),
            "n_exact_or_containing": sum(t[3] in ("exact", "wt_in_record") for t in h),
            "best_frac": round(h[0][0], 3) if h else 0.0,
            "best_record_len": h[0][1] if h else None,
            "best_relation": h[0][3] if h else "",
            "top_records": ";".join(t[2] for t in h[:5]),
        })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/probing_coverage.csv", index=False)
    print(f"searched {n_rec} RMDB records, k={k}\n")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(out.drop(columns="top_records").to_string(index=False))
    print(f"\nassays with a near-identical record (frac >= 0.9): "
          f"{(out['n_records_frac>=0.9'] > 0).sum()} / {len(out)}")


if __name__ == "__main__":
    main()
