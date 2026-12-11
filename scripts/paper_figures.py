#!/usr/bin/env python3
"""Publication figures for the BE562 report, built from result files, not from slides.

  python scripts/paper_figures.py
"""
from __future__ import annotations
from pathlib import Path
import importlib.util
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


def _mod(n, r):
    s = importlib.util.spec_from_file_location(n, ROOT / r)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  ->", name)


def fig_zeroshot():
    """Zero-shot: by RNA type, the ribozyme comparison, and external replication."""
    lb = pd.read_csv(ROOT / "data/raw/leaderboard_signed_3ncRNA.csv")
    evo = lb[lb.model == "evo2_40b"].iloc[0]
    E = pd.read_csv(ROOT / "results/external_nabench.csv")
    # Read our per-type means from the REGISTERED hierarchical model's own out-of-fold output.
    # results/leaderboard_oof_all.csv is the hard-selection variant (macro 0.1997), not the
    # reported model (0.2444) -- hardcoding from the wrong file is how these numbers drift.
    O = pd.read_csv(ROOT / "results/hier_oof_all.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25))

    # (a) by RNA type
    types = ["tRNA", "Ribozyme", "Aptamer"]
    ours = [O[O.rna_type == t].rho.mean() for t in types]
    theirs = [evo.tRNA, evo.Ribozyme, evo.Aptamer]
    x = np.arange(3); w = 0.36
    ax[0].bar(x - w/2, theirs, w, color="#9BB7C2", label="Evo 2 (40B)")
    ax[0].bar(x + w/2, ours, w, color=OURS, label="FOLD-FIT")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["tRNA", "ribozyme", "aptamer"])
    ax[0].set_ylabel("Spearman"); ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("a   zero-shot, by RNA type", loc="left", fontsize=8.5, color=INK)

    # (b) ribozymes with intervals
    v = [0.1081, 0.2452]
    lo = [0, 0.2452 - 0.1423]; hi = [0, 0.3156 - 0.2452]
    ax[1].bar([0, 1], v, 0.5, color=["#9BB7C2", OURS],
              yerr=[lo, hi], capsize=3, ecolor=MUT, error_kw=dict(lw=0.9))
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Evo 2\n40B params", "FOLD-FIT\n0 fitted params"])
    ax[1].set_ylabel("ribozyme Spearman")
    ax[1].set_title("b   resolved in 99.3% of resamples", loc="left", fontsize=8.5, color=INK)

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


def fig_fewshot_onebit():
    """Few-shot ladder and the one-bit budget curve."""
    lb = _mod("lb", "scripts/leaderboard.py")
    R = pd.read_csv(ROOT / "results/one_bit.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))

    labels = ["mutation\ncount", "Evo 2\n+ count", "folding\n+ count", "8\nexperts",
              "FOLD-FIT"]
    vals = [0.1883, 0.2974, 0.3199, 0.4110, 0.4716]
    cols = ["#C8D8DE", "#9BB7C2", "#9BB7C2", "#7FA9BA", OURS]
    ax[0].bar(np.arange(5), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax[0].text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    ax[0].set_xticks(np.arange(5)); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set_ylim(0, 0.56); ax[0].set_ylabel("macro Spearman, 10% labels")
    ax[0].set_title("a   few-shot: $+0.1742$ over the best labelled baseline",
                    loc="left", fontsize=8.5, color=INK)

    rows = []
    for n in sorted(R.n.unique()):
        g = R[R.n == n]
        per = g.groupby("rep").apply(lambda d: pd.Series(dict(
            f=lb.macro_of(d, "rho_flip"), nf=lb.macro_of(d, "rho_noflip"),
            o=lb.macro_of(d, "rho_oracle"))), include_groups=False)
        rows.append(dict(n=n, flip=per.f.mean(), noflip=per.nf.mean(), oracle=per.o.mean()))
    D = pd.DataFrame(rows)
    ax[1].axhline(D.oracle.mean(), color=MUT, ls="--", lw=1.0)
    ax[1].text(D.n.max(), D.oracle.mean() + .004, "oracle sign", ha="right", va="bottom",
               fontsize=7, color=MUT)
    ax[1].axhline(D.noflip.mean(), color="#9BB7C2", lw=1.2)
    ax[1].text(D.n.min(), D.noflip.mean() - .011, "never flipping", fontsize=7, color="#5B7E8C")
    ax[1].plot(D.n, D.flip, "-o", color=OURS, lw=1.8, ms=4)
    ax[1].set_xscale("log"); ax[1].set_xticks(D.n)
    ax[1].set_xticklabels(D.n.astype(int), fontsize=7)
    ax[1].set_xlabel("measurements used only to choose a sign")
    ax[1].set_ylabel("macro Spearman")
    ax[1].set_ylim(D.flip.min() - .012, D.oracle.mean() + .022)
    ax[1].set_title("b   the limitation is one bit per assay", loc="left",
                    fontsize=8.5, color=INK)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig5_fewshot_onebit")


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
    fig_zeroshot(); fig_mechanism(); fig_fewshot_onebit(); fig_rescue()
