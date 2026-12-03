#!/usr/bin/env python3
"""The out-of-scope negative control (PROJECT.md scope note; PREREG Amendment 8).

PROJECT.md restricts the primary analysis to structured non-coding RNAs and says splicing,
translation and coding assays are "reported separately as out-of-scope controls, because the
hypothesis does not predict them". That makes them a falsification test rather than a footnote: if
our folding score ranked mutations just as well on protein-coding assays, where fitness is set by
the protein and not by an RNA fold, then its success on ribozymes would not be evidence for the
ensemble mechanism.

The control is especially sharp for the Tsuboyama 2023 assays, where RNAGym represents each variant
as a nucleotide sequence and many of the substitutions are synonymous: the measured quantity is
protein stability, so an RNA-folding score is being asked to predict differences between sequences
whose protein is identical. Any correlation there is the score reading something other than
function.

Score: `bhatt`, the pre-registered primary (PREREG Amendment 1 F) — the Bhattacharyya coefficient
between the variant's and the wild type's per-nucleotide pairing-state marginals. It is
reference-free, which is what makes this control possible at all: coding mRNAs have no functional
secondary structure to use as a reference. `overlap` and the stability baseline `S1` come along.

Eligibility, declared before computing: every assay outside the three ncRNA categories whose
construct is **<= 425 nt**, the length of the longest in-scope assay (Soo_2021), so the folding
cost and numerical reliability match what the project already does. No other filter.

  python scripts/out_of_scope_control.py --workers 16
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import RNA  # noqa: E402
from scipy import stats  # noqa: E402

from foldfit.evaluate import partial_spearman  # noqa: E402
from foldfit.physics import ensemble_overlap, pair_marginals, rt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_LEN = 425           # the longest in-scope assay (Soo_2021_ribozyme)
NCRNA = ["Ribozyme", "tRNA", "Aptamer"]
_WT = None


def _init(wt_seq):
    """Fold the wild type once per worker and keep its marginals."""
    global _WT
    fc = RNA.fold_compound(wt_seq)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    P, unp = pair_marginals(fc, len(wt_seq))
    _WT = (P, unp, -g / rt())


def _work(seq):
    P_wt, unp_wt, logz_wt = _WT
    fc = RNA.fold_compound(seq)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    P, unp = pair_marginals(fc, len(seq))
    ov, bh = ensemble_overlap(P, unp, P_wt, unp_wt)
    return ov, bh, (-g / rt()) - logz_wt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    a = ap.parse_args()
    ref = pd.read_parquet(ROOT / "data/raw/rnagym/fitness_prediction/reference_sheet_final.parquet")
    oos = ref[~ref.rna_type.isin(NCRNA)].copy()
    oos["length"] = oos.raw_construct_seq.str.len()
    oos = oos[oos.length <= a.max_len].sort_values("length")
    print(f"{len(oos)} out-of-scope assays with construct <= {a.max_len} nt "
          f"(of {len(ref) - 31} out of scope)", flush=True)
    out_dir = ROOT / "data/processed/scores_out_of_scope"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, r in oos.iterrows():
        path = out_dir / f"{r.dms_id}.parquet"
        if path.exists():
            d = pd.read_parquet(path)
        else:
            src = pd.read_parquet(ROOT / f"data/raw/rnagym/fitness_prediction/assays/{r.dms_id}.parquet")
            src["y"] = pd.to_numeric(src.dms_score, errors="coerce")
            src = src[np.isfinite(src.y)].reset_index(drop=True)
            seqs = src.sequence.str.upper().str.replace("T", "U", regex=False)
            wt = r.raw_construct_seq.upper().replace("T", "U")
            assert all(len(s) == len(wt) for s in seqs[:50]), r.dms_id
            with Pool(a.workers, initializer=_init, initargs=(wt,)) as pool:
                res = pool.map(_work, seqs.tolist(), chunksize=16)
            d = pd.DataFrame(res, columns=["overlap", "bhatt", "S1"]).assign(
                mutant=src.mutant.values, y=src.y.values,
                n_mut=src.mutant.str.count(",") + 1)
            d.to_parquet(path, index=False)
        sp = lambda c: float(stats.spearmanr(d[c], d.y).correlation)
        # POST-HOC (added 2026-12-02, log 21): the registered test above is the raw Spearman, but
        # bhatt is an ensemble distance from wild type and so grows with the number of substitutions,
        # which is itself the dominant determinant of protein stability in Tsuboyama 2023 (median 8-18
        # mutations per variant). Two ways of removing that confound, reported alongside, never instead:
        # the count-controlled partial Spearman used everywhere else in the project, and the raw
        # Spearman restricted to single mutants, where the confound cannot act at all.
        cc = lambda c: partial_spearman(d[c].to_numpy(float), d.y.to_numpy(float),
                                        -d.n_mut.to_numpy(float))
        one = d[d.n_mut == 1]
        sp1 = (float(stats.spearmanr(one.bhatt, one.y).correlation) if len(one) >= 10
               and one.bhatt.std() > 0 else np.nan)
        rows.append(dict(assay=r.dms_id, rna_type=r.rna_type, length=r.length, n=len(d),
                         n_mut_median=float(d.n_mut.median()), n_single=int(len(one)),
                         bhatt=sp("bhatt"), overlap=sp("overlap"), S1=sp("S1"),
                         bhatt_cc=cc("bhatt"), S1_cc=cc("S1"), bhatt_single=sp1))
        print(f"  {r.dms_id:34s} n={len(d):6d}  bhatt {rows[-1]['bhatt']:+.3f}  "
              f"S1 {rows[-1]['S1']:+.3f}  bhatt|n_mut {rows[-1]['bhatt_cc']:+.3f}  "
              f"bhatt(1-mut, n={len(one):5d}) {sp1:+.3f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "results/out_of_scope_control.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== out-of-scope assays (hypothesis does not predict these) ===")
    print(R.to_string(index=False, float_format=lambda v: f"{v: .3f}"))

    ins = pd.read_csv(ROOT / "results/final_eval_all.csv")
    col = "rho" if "rho" in ins.columns else ins.columns[1]
    inb = ins[ins.get("score", pd.Series(dtype=str)).eq("bhatt")] if "score" in ins else None
    print("\n=== bhatt: in scope vs out of scope ===")
    print(f"  out of scope ({len(R)} assays, {R.length.min()}-{R.length.max()} nt): "
          f"mean {R.bhatt.mean():+.4f}, median {R.bhatt.median():+.4f}, "
          f"|rho| > 0.1 in {(R.bhatt.abs() > 0.1).sum()}/{len(R)}")
    if inb is not None and len(inb):
        print(f"  in scope (31 ncRNA assays): mean {inb[col].mean():+.4f}, "
              f"median {inb[col].median():+.4f}")
    else:
        print("  in scope: see results/log.md 17 (ribozyme mean 0.1724, macro 0.1875)")
    print(f"\n  one-sided Wilcoxon of out-of-scope bhatt vs 0: "
          f"p {stats.wilcoxon(R.bhatt).pvalue:.4f} (two-sided)")

    # the registered control group on its own, and the two confound-free versions of it
    C = R[R.rna_type == "mRNA-coding"]
    print(f"\n=== the registered control group: {len(C)} mRNA-coding assays ===")
    for col, lab in [("bhatt", "bhatt, as registered       "),
                     ("bhatt_cc", "bhatt | mutation count     "),
                     ("bhatt_single", "bhatt, single mutants only ")]:
        v = C[col].dropna()
        print(f"  {lab} mean {v.mean():+.4f}  median {v.median():+.4f}  "
              f"|rho| > 0.1 in {(v.abs() > 0.1).sum()}/{len(v)}  "
              f"Wilcoxon p {stats.wilcoxon(v).pvalue:.4f}" if len(v) > 5 else
              f"  {lab} n too small ({len(v)})")
    print("-> results/out_of_scope_control.csv")


if __name__ == "__main__":
    main()
