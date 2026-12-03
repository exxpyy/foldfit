"""Stage 0: reference (functional) structure for every structured-RNA assay.

Rule (recorded in docs/data_notes.md before any scoring):
  * best cmscan hit against the candidate Rfam CMs is accepted if E <= 1e-3 and the family matches the
    annotated RNA type, or E <= 1e-5 otherwise;
  * accepted: Rfam consensus inside the hit (pairs enforced, other covered positions unpaired),
    free folding outside it;
  * not accepted: WT MFE (ViennaRNA 2.7.2, 37 C), flagged as mfe_fallback.

Usage: python scripts/build_references.py
"""
import RNA
import pandas as pd

from foldfit.structures import cm_reference, pair_f1, validate_reference

REF = "data/raw/rnagym/fitness_prediction/reference_sheet_final.parquet"
TBL = "data/processed/rfam/cmscan.tbl"

# family names consistent with each assay's annotated RNA type (from reference_sheet rna_type_granular)
EXPECTED = {
    "glmS": ["Andreasson_2020_ribozyme"],
    "CPEB3_ribozyme": ["Beck_2022_ribozyme", "Roberts_2023_cepeb3_ribozyme", "Zhang_2020_cpeb3_ribozyme"],
    "tRNA": ["Domingo_2018_tRNA", "Guy_2014_tRNA", "Li_2016_tRNA"],
    "Purine": ["Kobori_2015_ribozyme_j12", "Kobori_2015_ribozyme_p4"],  # guanine aptamer inserted
    "Twister-P1": ["Kobori_2015_ribozyme_tw", "Kobori_2016_osa_ribozyme", "Roberts_2023_tw_ribozyme"],
    "Twister-P3": ["Kobori_2015_ribozyme_tw", "Kobori_2016_osa_ribozyme", "Roberts_2023_tw_ribozyme"],
    "Twister-P5": ["Kobori_2015_ribozyme_tw", "Kobori_2016_osa_ribozyme", "Roberts_2023_tw_ribozyme"],
    "Twister-sister": ["Zhang_2024_line1_mini_ribozyme", "Zhang_2024_line1_full_ribozyme", "Zhang_2024_OR4K15_ribozyme"],
    "Pistol": ["Kobori_2018_ribozyme"],
    "drz-agam-2-2": ["Kobori_2015_ribozyme_j12", "Kobori_2015_ribozyme_p4"],  # HDV-like scaffold
    "HDV_ribozyme": ["Roberts_2023_HDV_ribozyme"],
    "Hairpin": ["Roberts_2023_hp_ribozyme"],
    "Intron_gpI": ["Peri_2022_ribozyme", "Soo_2021_ribozyme"],
    "Hammerhead_1": ["Roberts_2023_hh_ribozyme"], "Hammerhead_3": ["Roberts_2023_hh_ribozyme"],
    "Hammerhead_II": ["Roberts_2023_hh_ribozyme"],
}


def main():
    ref = pd.read_parquet(REF).set_index("dms_id")
    assays = ref[ref.rna_type.isin(["Ribozyme", "tRNA", "Aptamer"])].index
    cols = ["target", "acc", "query", "qacc", "mdl", "mdl_from", "mdl_to", "seq_from", "seq_to", "strand",
            "trunc", "pass", "gc", "bias", "score", "E", "inc", "desc"]
    recs = [l.split(maxsplit=17)[:17] for l in open(TBL) if not l.startswith("#")]
    hits = pd.DataFrame(recs, columns=cols[:17])
    for c in ["mdl_from", "mdl_to", "seq_from", "seq_to", "score", "E"]:
        hits[c] = pd.to_numeric(hits[c])
    best = hits.sort_values("E").groupby("query").head(1).set_index("query")
    rows = []
    for a in assays:
        wt = ref.loc[a, "raw_construct_seq"].upper().replace("T", "U")
        mfe, _ = RNA.fold_compound(wt).mfe()
        row = dict(assay_id=a, length=len(wt), wt_seq=wt, mfe_structure=mfe)
        h = best.loc[a] if a in best.index else None
        accepted = False
        if h is not None:
            match = a in {k.lower(): v for k, v in EXPECTED.items()}.get(h.target.lower(), [])
            accepted = (h.E <= 1e-3 and match) or h.E <= 1e-5
            row.update(rfam_family=h.target, rfam_acc=h.acc, cmscan_E=h.E, hit_from=int(h.seq_from),
                       hit_to=int(h.seq_to), family_matches_annotation=match)
        if accepted:
            db, info = cm_reference(wt, h.target, int(h.seq_from), int(h.seq_to), f"data/processed/rfam/tmp_{a}")
            row.update(ref_structure_source=f"Rfam {h.acc} ({h.target}) via cmalign + free folding outside hit",
                       hit_coverage=(h.seq_to - h.seq_from + 1) / len(wt), **info)
        else:
            db = mfe
            row.update(ref_structure_source="mfe_fallback (WT MFE, ViennaRNA 2.7.2, 37C)", hit_coverage=0.0)
        validate_reference(db, wt)
        row.update(ref_structure=db, n_ref_pairs=db.count("("), f1_ref_vs_mfe=pair_f1(db, mfe))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv("data/processed/reference_structures.csv", index=False)
    show = ["assay_id", "length", "rfam_family", "cmscan_E", "hit_coverage", "n_rfam_pairs", "n_ref_pairs", "f1_ref_vs_mfe"]
    print(out[show].to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
