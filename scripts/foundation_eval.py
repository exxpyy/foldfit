"""Foundation evaluation on DEVELOPMENT assays: signed Spearman of every score, best LM, complementarity.

Also applies the pre-registered rule for MechMix's ensemble score: the candidate in
{S2, S3, soft_0.5, soft_1.0, soft_2.0} with the highest median dev Spearman on 1-2 substitution variants.

Usage: python scripts/foundation_eval.py
Writes: results/foundation_dev_spearman.csv, results/foundation_dev_summary.md
"""
import glob

import numpy as np
import pandas as pd

from foldfit.data import registry
from foldfit.evaluate import bootstrap_ci, partial_spearman, permutation_p, spearman

PHYS = ["S1", "S2", "S3", "S4", "S2_struct", "soft_0.5", "soft_1.0", "soft_2.0"]
LMS = ["lm_evo2", "lm_evo1.5", "lm_evo1", "lm_RNAErnie", "lm_RNA-FM", "lm_NT", "lm_GenSLM", "lm_rinalmo"]
MECH_CANDIDATES = ["S2", "S3", "soft_0.5", "soft_1.0", "soft_2.0"]


def main():
    reg = registry()
    dev = reg.index[reg.split == "dev"]
    rows = []
    for a in dev:
        d = pd.read_parquet(f"data/processed/scores/{a}.parquet")
        for subset, dd in [("all", d), ("le2", d[d.n_mut <= 2]), ("single", d[d.n_mut == 1]), ("double", d[d.n_mut == 2])]:
            for s in PHYS + ["pssm"] + LMS:
                if dd[s].notna().sum() < 10:
                    continue
                rows.append(dict(assay=a, subset=subset, score=s, n=len(dd), rho=spearman(dd[s], dd.y)))
    res = pd.DataFrame(rows)
    res = res.merge(reg[["rna_type", "family_group", "ref_structure_source"]], left_on="assay", right_index=True)
    res["ref_src"] = np.where(res.ref_structure_source.str.startswith("Rfam"), "rfam", "mfe_fallback")
    res.to_csv("results/foundation_dev_spearman.csv", index=False)

    allv = res[res.subset == "all"].pivot(index="assay", columns="score", values="rho")
    med = allv.median().sort_values(ascending=False)
    best_lm = med[LMS].idxmax()
    le2 = res[res.subset == "le2"].pivot(index="assay", columns="score", values="rho")
    mech_choice = le2[MECH_CANDIDATES].median().idxmax()

    # S3 vs best LM per assay, with CIs, permutation p and partial Spearman (S3 | best LM)
    comp = []
    for a in dev:
        d = pd.read_parquet(f"data/processed/scores/{a}.parquet").dropna(subset=[best_lm])
        lo, hi = bootstrap_ci(d.S3, d.y, n_boot=500)
        comp.append(dict(assay=a, rna_type=reg.loc[a, "rna_type"], n=len(d),
                         ref_src="rfam" if reg.loc[a, "ref_structure_source"].startswith("Rfam") else "mfe_fallback",
                         S3=spearman(d.S3, d.y), S3_ci=f"[{lo:.2f}, {hi:.2f}]",
                         S3_perm_p=permutation_p(d.S3, d.y, n_perm=200),
                         best_soft=spearman(d[mech_choice], d.y), best_lm=spearman(d[best_lm], d.y),
                         partial_S3_given_lm=partial_spearman(d.S3, d.y, d[[best_lm]].values)))
    comp = pd.DataFrame(comp)
    comp.to_csv("results/foundation_dev_s3_vs_lm.csv", index=False)

    with open("results/foundation_dev_summary.md", "w") as f:
        f.write("# Foundation, development assays only (21)\n\n")
        f.write("Signed Spearman, all scored variants. Median over assays:\n\n")
        f.write(med.round(3).to_frame("median_rho").to_markdown() + "\n\n")
        f.write(f"Best LM on dev (pre-registered rule): **{best_lm}**\n\n")
        f.write(f"MechMix ensemble score (pre-registered rule, median dev Spearman on 1-2 substitution variants): **{mech_choice}**\n\n")
        f.write(le2[MECH_CANDIDATES].median().round(3).to_frame("median_rho_le2").to_markdown() + "\n\n")
        f.write("S3 vs best LM per assay:\n\n" + comp.round(3).to_markdown(index=False) + "\n\n")
        f.write(f"S3 > best LM in {(comp.S3 > comp.best_lm).sum()}/{len(comp)} dev assays; "
                f"{mech_choice} > best LM in {(comp.best_soft > comp.best_lm).sum()}/{len(comp)}.\n")
        by_type = allv.join(reg.rna_type).groupby("rna_type")[["S3", mech_choice, best_lm]].median()
        f.write("\nMedian by RNA type:\n\n" + by_type.round(3).to_markdown() + "\n")
        by_src = res[(res.subset == "all") & res.score.isin(["S3", mech_choice, best_lm])].groupby(["ref_src", "score"]).rho.median().unstack()
        f.write("\nMedian by reference-structure source:\n\n" + by_src.round(3).to_markdown() + "\n")
    print(open("results/foundation_dev_summary.md").read())


if __name__ == "__main__":
    main()
