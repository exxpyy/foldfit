"""Summarize MechMix development results (T1, T2, T3, identifiability) into a table, a report and figures.

Usage: python scripts/summarize_mechmix.py
Writes: results/approach45_dev.md, results/approach45_dev_table.csv, results/figures/*.png
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import mannwhitneyu

from foldfit.data import registry

FIG = "results/figures"


def boot_median_ci(v, n=2000, seed=562):
    v = np.asarray([x for x in v if np.isfinite(x)])
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return np.median(v), *np.quantile(meds, [0.025, 0.975])


def main():
    reg = registry()
    os.makedirs(FIG, exist_ok=True)
    R = {json.load(open(f))["assay"]: json.load(open(f)) for f in glob.glob("results/mechmix/*.json")}
    rows = []
    for a, r in sorted(R.items()):
        row = dict(assay=a, rna_type=reg.loc[a, "rna_type"],
                   ref="rfam" if reg.loc[a, "ref_structure_source"].startswith("Rfam") else "mfe",
                   n=r["n"], n_single=r["n_single"], n_double=r["n_double"],
                   pi=r["full_fit"]["pi"], delta=r["full_fit"]["delta"],
                   ident_auroc=r["identifiability"]["auroc_z"],
                   # effect of one site mutation on y at WT, in SD units of transformed y (parameter-free summary)
                   site_effect_y=r["full_fit"]["b1"] * (expit(r["full_fit"]["k"] * r["full_fit"]["delta"] + r["full_fit"]["c"]) - expit(r["full_fit"]["c"])))
        row["ident_ok"] = bool(np.isfinite(row["ident_auroc"]) and row["ident_auroc"] >= 0.8)
        for m, v in r["t1"].items():
            row[f"t1_lpd_{m}"] = v["mean_lpd"]
        row["t1_gain_vs_best_switchoff"] = r["t1"]["mixture"]["mean_lpd"] - max(r["t1"]["ensemble_only"]["mean_lpd"], r["t1"]["site_only"]["mean_lpd"])
        if "t2" in r:
            t2 = r["t2"]
            for k, v in t2["spearman_doubles"].items():
                row[f"t2_rho_{k}"] = v
            for k, v in t2["partial_spearman_doubles_given_additive"].items():
                row[f"t2_partial_{k}"] = v
            for k, v in t2["spearman_epistasis"].items():
                row[f"t2_eps_{k}"] = v
            for k, v in t2["rescue_auroc"].items():
                row[f"t2_rescue_{k}"] = v
            for cls, dd in t2["rescue_auroc_by_class"].items():
                for k, v in dd.items():
                    row[f"t2_rescue_{cls}_{k}"] = v
            row["n_rescue"], row["n_rescue_pair_restoring"] = t2["n_rescue"], t2["n_rescue_pair_restoring"]
        t3 = r["t3"]
        row.update(frac_site_positions=t3["frac_site_positions"], frac_deleterious_at_site=t3["frac_deleterious_singles_at_site"],
                   frac_site_paired=t3["frac_site_paired"], frac_site_unpaired=t3["frac_site_unpaired"],
                   anticodon=t3.get("anticodon"), anticodon_q=t3.get("anticodon_q"), anticodon_p=t3.get("anticodon_mwu_p"),
                   q_vs_conservation=t3.get("spearman_q_vs_conservation"))
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv("results/approach45_dev_table.csv", index=False)

    L = ["# Approaches 4 + 5 (MechMix): development assays only\n",
         "These are exploratory development results. Held-out assays have not been run. Each number comes from `scripts/run_mechmix.py` (score in each JSON) and `scripts/summarize_mechmix.py`.\n"]
    fails = T[~T.ident_ok]
    L.append(f"\n## Identifiability (simulated data with known z)\n\nAUROC of z recovery: median {T.ident_auroc.median():.3f}; "
             f"{T.ident_ok.sum()}/{len(T)} assays pass the pre-registered 0.8 gate. Failing or undefined (too few mutated positions): "
             + ", ".join(f"{a} (AUROC {v:.2f}, {int(R[a]['identifiability']['n_pos'])} positions)" for a, v in zip(fails.assay, fails.ident_auroc))
             + ". These are excluded from the T3 biological summaries.\n")
    cols = ["t1_lpd_mixture", "t1_lpd_ensemble_only", "t1_lpd_site_only", "t1_lpd_additive_ge"]
    med, lo, hi = boot_median_ci(T.t1_gain_vs_best_switchoff)
    L.append("\n## T1: 5-fold CV, held-out log predictive density per variant (higher is better)\n\n"
             + T[["assay"] + cols + ["t1_gain_vs_best_switchoff"]].round(3).to_markdown(index=False)
             + f"\n\nMixture beats both switch-offs in {(T.t1_gain_vs_best_switchoff > 0).sum()}/{len(T)} assays; "
               f"median gain {med:.3f} [{lo:.3f}, {hi:.3f}] (bootstrap over assays). "
               f"The additive per-mutation model beats the mixture in {(T.t1_lpd_additive_ge > T.t1_lpd_mixture).sum()}/{len(T)}.\n")
    T2 = T.dropna(subset=["t2_rho_additive"]) if "t2_rho_additive" in T else T.iloc[:0]
    if len(T2):
        rc = [c for c in T2.columns if c.startswith("t2_rho_")]
        L.append(f"\n## T2: fit on singles only, predict doubles ({len(T2)} assays with >= 500 doubles)\n\nSpearman with measured doubles:\n\n"
                 + T2[["assay"] + rc].round(3).to_markdown(index=False) + "\n\nMedians:\n\n" + T2[rc].median().round(3).to_frame("median").to_markdown() + "\n")
        pc = [c for c in T2.columns if c.startswith("t2_partial_")]
        L.append("\nPartial Spearman with doubles given the additive prediction (information beyond additivity):\n\n"
                 + T2[["assay"] + pc].round(3).to_markdown(index=False) + "\n\nMedians:\n\n" + T2[pc].median().round(3).to_frame("median").to_markdown() + "\n")
        ec = [c for c in T2.columns if c.startswith("t2_eps_")]
        L.append("\nPredicted interaction vs measured epistasis (Spearman):\n\n" + T2[["assay"] + ec].round(3).to_markdown(index=False)
                 + "\n\nMedians:\n\n" + T2[ec].median().round(3).to_frame("median").to_markdown() + "\n")
        rcols = [c for c in T2.columns if c.startswith("t2_rescue_") and c.count("_") == 3 or c in ["t2_rescue_ensemble_dS", "t2_rescue_gated_dS", "t2_rescue_mfe_dS4", "t2_rescue_evo2_ds"]]
        rcols = [c for c in ["t2_rescue_ensemble_dS", "t2_rescue_gated_dS", "t2_rescue_mfe_dS4", "t2_rescue_evo2_ds"] if c in T2]
        pr = [c for c in T2.columns if c.startswith("t2_rescue_pair_restoring_")]
        di = [c for c in T2.columns if c.startswith("t2_rescue_distal_")]
        L.append("\nRescue AUROC (all rescue events / pair-restoring only / distal only):\n\n"
                 + T2[["assay", "n_rescue", "n_rescue_pair_restoring"] + rcols + pr + di].round(3).to_markdown(index=False)
                 + "\n\nMedians:\n\n" + T2[rcols + pr + di].median().round(3).to_frame("median").to_markdown()
                 + f"\n\nPair-restoring share of rescue events: {T2.n_rescue_pair_restoring.sum()}/{T2.n_rescue.sum()} "
                   f"({T2.n_rescue_pair_restoring.sum() / max(T2.n_rescue.sum(), 1):.1%}).\n")
    G = T[T.ident_ok]
    L.append("\n## T3: biology (assays passing the identifiability gate)\n\n"
             + G[["assay", "rna_type", "ref", "pi", "site_effect_y", "frac_site_positions", "frac_deleterious_at_site",
                  "frac_site_paired", "frac_site_unpaired", "q_vs_conservation"]].round(3).to_markdown(index=False)
             + f"\n\nMedian fraction of positions called site: {G.frac_site_positions.median():.2f}; median fraction of deleterious singles "
               f"(bottom quartile) at site positions: {G.frac_deleterious_at_site.median():.2f}. Site calls are more frequent at unpaired than paired "
               f"reference positions in {(G.frac_site_unpaired > G.frac_site_paired).sum()}/{G.frac_site_paired.notna().sum()} assays "
               f"(Rfam references: {((G.ref == 'rfam') & (G.frac_site_unpaired > G.frac_site_paired)).sum()}/{(G.ref == 'rfam').sum()}).")
    anti, other = [], []
    for a in [x for x in ["Domingo_2018_tRNA", "Guy_2014_tRNA", "Li_2016_tRNA"] if x in R]:
        pp = pd.read_csv(f"results/mechmix/{a}_positions.csv")
        pp = pp[pp.observed]
        anti += pp[pp.anticodon].q_site.tolist(); other += pp[~pp.anticodon].q_site.tolist()
    if anti:
        L.append(f"\n\nPre-registered pooled anticodon test: {len(anti)} anticodon positions with data (Li_2016 only; Domingo_2018 and Guy_2014 "
                 f"have no single/double mutants at the anticodon), median P(site) {np.median(anti):.2f} vs {np.median(other):.2f} elsewhere, "
                 f"one-sided Mann-Whitney p = {mannwhitneyu(anti, other, alternative='greater').pvalue:.3f}.\n")
    tr = T[T.rna_type == "tRNA"]
    if len(tr):
        L.append("\n\ntRNA anticodon sanity check (pre-registered, development):\n\n"
                 + tr[["assay", "anticodon", "anticodon_q", "anticodon_p"]].to_markdown(index=False) + "\n")
    open("results/approach45_dev.md", "w").write("\n".join(L))
    print("\n".join(L))

    # figures
    if len(T2):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        order = T2.sort_values("t2_rho_additive").assay
        x = np.arange(len(order))
        for k, mk, lab in [("t2_rho_additive", "o", "additive (singles only)"), ("t2_rho_additive+ensemble_epistasis", "s", "additive + ensemble epistasis"),
                           ("t2_rho_evo2", "^", "Evo 2 7B (zero-shot)")]:
            if k in T2:
                ax[0].plot(T2.set_index("assay").loc[order, k].values, x, mk, label=lab)
        ax[0].set_yticks(x, [o.replace("_ribozyme", "") for o in order], fontsize=7)
        ax[0].set_xlabel("Spearman with measured double mutants"); ax[0].legend(fontsize=7); ax[0].axvline(0, c="k", lw=0.5)
        ax[0].set_title("Predicting doubles from singles (dev)")
        b = T2[[c for c in ["t2_rescue_pair_restoring_ensemble_dS", "t2_rescue_distal_ensemble_dS", "t2_rescue_pair_restoring_evo2_ds", "t2_rescue_distal_evo2_ds"] if c in T2]]
        ax[1].boxplot([b[c].dropna() for c in b.columns], tick_labels=["ensemble\npair-restoring", "ensemble\ndistal", "Evo 2\npair-restoring", "Evo 2\ndistal"][:b.shape[1]])
        ax[1].axhline(0.5, c="k", lw=0.5, ls="--"); ax[1].set_ylabel("rescue AUROC"); ax[1].set_title("Which rescues does each model see?")
        fig.tight_layout(); fig.savefig(f"{FIG}/t2_doubles_rescue_dev.png", dpi=150); plt.close(fig)
    for a in [x for x in ["Li_2016_tRNA", "Roberts_2023_hh_ribozyme"] if x in R]:
        p = pd.read_csv(f"results/mechmix/{a}_positions.csv")
        fig, ax = plt.subplots(figsize=(11, 2.6))
        col = np.where(p.get("anticodon", False), "C3", np.where(p.paired_in_ref, "C0", "C1"))
        ax.bar(p.position, p.q_site, color=col)
        ax.set_xlabel("position"); ax.set_ylabel("P(site | data)"); ax.set_ylim(0, 1)
        ax.set_title(f"{a}: posterior that a position matters beyond the fold (blue = paired in s*, orange = unpaired, red = anticodon)", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{FIG}/positions_{a}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
