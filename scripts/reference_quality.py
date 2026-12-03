#!/usr/bin/env python3
"""How thermodynamically plausible is each assay's reference structure s*?

Every reference-anchored score (S2, S3, soft) assumes s* is a structure the energy model
actually visits. This script measures whether that holds, with three quantities computed on
the wild type only:

  p_ref        P(s*)            probability of the exact reference structure
  p_mfe        P(s_MFE)         probability of the model's own best structure
  log10 ratio  log10(p_ref/p_mfe)   how many orders of magnitude the reference is disfavoured
  agree_ref    1 - ensemble_defect(s*)   expected fraction of nucleotides in their s* state

P(exact structure) falls with length for any structure, so p_ref alone means little; the ratio
to p_mfe is the interpretable quantity. A large negative ratio says the energy model does not
fold this RNA into its reference at all, which makes S2 a difference of two vanishingly small
numbers and weakens S3.

Writes results/reference_quality.csv.

Usage: python scripts/reference_quality.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import RNA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foldfit.data import load_assay  # noqa: E402


def main() -> None:
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    rows = []
    for _, r in reg.iterrows():
        assay = r["assay_id"]
        try:
            _, wt = load_assay(assay)
        except Exception as exc:  # pragma: no cover
            print(f"skip {assay}: {exc}", file=sys.stderr)
            continue
        ref = r["ref_structure"]
        fc = RNA.fold_compound(wt)
        mfe_s, mfe_e = fc.mfe()
        fc.exp_params_rescale(mfe_e)
        _, g_ens = fc.pf()
        p_ref = fc.pr_structure(ref)
        p_mfe = fc.pr_structure(mfe_s)
        rows.append({
            "assay_id": assay,
            "split": r["split"],
            "rna_type": r["rna_type"],
            "length": r["length"],
            "ref_src": "mfe" if "mfe_fallback" in str(r["ref_structure_source"]) else "rfam",
            "n_ref_pairs": ref.count("("),
            "p_ref": p_ref,
            "p_mfe": p_mfe,
            "log10_ratio": math.log10(max(p_ref, 1e-300)) - math.log10(max(p_mfe, 1e-300)),
            "agree_ref": 1.0 - fc.ensemble_defect(ref),
            "ens_minus_mfe": g_ens - mfe_e,
        })

    d = pd.DataFrame(rows).sort_values("log10_ratio")
    out = ROOT / "results/reference_quality.csv"
    d.to_csv(out, index=False)

    pd.set_option("display.width", 250)
    cols = ["assay_id", "split", "rna_type", "length", "ref_src", "p_ref", "p_mfe",
            "log10_ratio", "agree_ref"]
    print(d[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print("\n--- by reference source ---")
    print(d.groupby("ref_src")[["log10_ratio", "agree_ref", "length"]]
          .median().to_string(float_format=lambda v: f"{v:.3f}"))

    rfam = d[d.ref_src == "rfam"]
    if len(rfam) > 2:
        from scipy import stats
        rho = stats.spearmanr(rfam.length, rfam.log10_ratio)
        print(f"\nRfam references: Spearman(length, log10 p_ref/p_mfe) = "
              f"{rho.correlation:.3f}  p = {rho.pvalue:.3g}  (n={len(rfam)})")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
