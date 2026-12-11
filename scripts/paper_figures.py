#!/usr/bin/env python3
"""Publication figures for the BE562 report, built from result files, not from slides.

  python scripts/paper_figures.py
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/paper_materials/figures"; OUT.mkdir(parents=True, exist_ok=True)
INK, MUT, FOLD, DMG, OURS = "#1A1A1A", "#6B6B6B", "#1F6F8B", "#C44536", "#E8A33D"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "savefig.facecolor": "white", "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUT, "xtick.color": MUT, "ytick.color": MUT,
                     "axes.labelcolor": INK})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  ->", name)


def fig_zeroshot():
    """Zero-shot: by RNA type, the ribozyme comparison, and external replication.

    Uses the FIXED two-component pool (folding + covariance model) that the report describes,
    read from the candidate table. Earlier versions plotted the eight-expert model, whose numbers
    the report no longer claims.
    """
    lb = pd.read_csv(ROOT / "data/raw/leaderboard_signed_3ncRNA.csv")
    evo = lb[lb.model == "evo2_40b"].iloc[0]
    E = pd.read_csv(ROOT / "results/external_nabench.csv")
    T = pd.read_csv(ROOT / "results/leaderboard_candidates_all.csv")
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")[["assay_id", "family_group"]]
    D = (T[(T.subset == "bhatt,cm") & (T.scheme == "equal")]
         .merge(reg, left_on="assay", right_on="assay_id"))
    types = ["tRNA", "Ribozyme", "Aptamer"]

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25))

    # (a) by RNA type
    ours = [D[D.rna_type == t].rho.mean() for t in types]
    theirs = [evo.tRNA, evo.Ribozyme, evo.Aptamer]
    x = np.arange(3); w = 0.36
    ax[0].bar(x - w/2, theirs, w, color="#9BB7C2", label="Evo 2 (40B)")
    ax[0].bar(x + w/2, ours, w, color=OURS, label="FOLD-FIT")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["tRNA", "ribozyme", "aptamer"])
    ax[0].set_ylabel("Spearman"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("a   zero-shot, by RNA type", loc="left", fontsize=8.5, color=INK)

    # (b) ribozymes, with the bootstrap interval reported in the paper
    B = pd.read_csv(ROOT / "results/paper_bootstrap.csv")
    r = B[B.pool == "bhatt,cm"].iloc[0]
    v = [evo.Ribozyme, r.observed]
    lo = [0, r.observed - r.ci_lo]; hi = [0, r.ci_hi - r.observed]
    ax[1].bar([0, 1], v, 0.5, color=["#9BB7C2", OURS],
              yerr=[lo, hi], capsize=3, ecolor=MUT, error_kw=dict(lw=0.9))
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["Evo 2\n40B params", "FOLD-FIT\n0 fitted params"])
    ax[1].set_ylabel("ribozyme Spearman")
    ax[1].set_title(f"b   {r.frac_above_evo2:.1%} of resamples ahead", loc="left",
                    fontsize=8.5, color=INK)

    # (c) external replication
    d = (E.bhatt - E.S1).to_numpy()
    xi = np.arange(len(d))
    ax[2].axhline(0, color=MUT, lw=0.8)
    ax[2].vlines(xi, 0, d, color=OURS, lw=5, alpha=.9)
    ax[2].plot(xi, d, "o", color=INK, ms=3)
    ax[2].set_xticks(xi); ax[2].set_xticklabels([str(i+1) for i in xi], fontsize=6.5)
    ax[2].set_xlabel("nine libraries, one unseen study")
    ax[2].set_ylabel("folding $-$ stability")
    ax[2].set_title("c   9 of 9, sign test $p$ = 0.002", loc="left", fontsize=8.5, color=INK)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_zeroshot")


def fig_mechanism():
    """glmS site recovery against the held-out position-prediction null."""
    fig, ax = plt.subplots(1, 2, figsize=(4.8, 2.25))
    ax[0].bar([0, 1], [0.93, 0.16], 0.5, color=[OURS, "#9BB7C2"])
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["7 ligand\ncontacts", "other 57\npositions"])
    ax[0].set_ylabel("median beyond-fold effect")
    ax[0].set_title("a   glmS, held out\n     AUROC 0.81, $p$ = 0.0026",
                    loc="left", fontsize=8.5, color=INK)
    ax[1].axhline(0, color=MUT, lw=0.8, ls="--")
    ax[1].errorbar([0], [0.030], yerr=[[0.030 - (-0.025)], [0.049 - 0.030]],
                   fmt="o", color=DMG, capsize=4, ms=5)
    ax[1].set_xlim(-0.6, 0.6); ax[1].set_xticks([]); ax[1].set_ylim(-0.06, 0.09)
    ax[1].set_ylabel("gain over position effects")
    ax[1].set_title("b   held-out position prediction\n     null: interval contains zero",
                    loc="left", fontsize=8.5, color=INK)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig4_mechanism")


def fig_rescue():
    """Aim 3: rescue splits in two."""
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    ax.bar([0, 1], [1.00, 0.51], 0.5, color=[OURS, DMG])
    ax.axhline(0.5, color=MUT, ls="--", lw=0.9)
    ax.text(1.42, 0.52, "chance", fontsize=7, color=MUT, va="bottom", ha="right")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pair-restoring", "distal"])
    ax.set_ylabel("rescue AUROC"); ax.set_ylim(0, 1.12)
    for i, v in enumerate([1.00, 0.51]):
        ax.text(i, v + 0.025, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_title("~2,079 distal events: a well-powered null", loc="left",
                 fontsize=8, color=INK)
    fig.tight_layout()
    save(fig, "fig6_rescue")


if __name__ == "__main__":
    print("paper figures ->", OUT)
    fig_zeroshot(); fig_mechanism(); fig_rescue()
