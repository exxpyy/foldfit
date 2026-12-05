#!/usr/bin/env python3
"""The paper's figures. Reads only committed result tables; computes no new model output.

Three figures, each the visual form of one claim:

  fig1_fewshot.pdf   the paired few-shot result: every assay improves, so the claim does not
                     depend on which assays were picked. A slope (dumbbell) chart, because the
                     data's job is a PAIRED change per assay, not two independent distributions.
  fig2_bycount.pdf   Spearman within mutation count on ribozymes, ours against five published
                     models. A line chart, because mutation count is an ordered variable.
  fig3_leaderboard.pdf  the published macro ranking with our bootstrap interval. A horizontal
                     bar chart, because the job is magnitude with named identities.

Colour follows the reference categorical palette in its documented slot order (that order is the
colour-vision-safety mechanism, so it is not re-ordered here). Light-mode slots below 3:1 contrast
carry direct value labels, which is the documented relief rule. Every figure also writes its own
source numbers to results/figures/<name>.csv, so the table view always exists.

  python scripts/figures.py
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
V02 = ROOT / "data/raw/rnagym_v02"

# reference categorical palette, documented slot order
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
         magenta="#ee7fac", green="#008a17", violet="#6a4ce2", red="#ec4647")
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def tidy(ax, xlabel=None, ylabel=None, title=None, sub=None, wrap=96):
    """Title above subtitle above the axes.

    Offsets are in POINTS, not axes fractions, so the spacing tracks the font size rather than the
    figure's aspect ratio -- an axes-fraction offset silently collapses on a short, wide axes.
    """
    LH = 11.0                                   # line height in points for the 8pt subtitle
    lines = textwrap.wrap(sub, wrap) if sub else []
    for i, ln in enumerate(lines):
        ax.annotate(ln, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 4 + LH * (len(lines) - 1 - i)), textcoords="offset points",
                    color=INK2, fontsize=8, va="bottom", ha="left", annotation_clip=False)
    if title:
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 8 + LH * len(lines) + 2), textcoords="offset points",
                    color=INK, fontsize=10, fontweight="bold", va="bottom", ha="left",
                    annotation_clip=False)
    ax.set_xlabel(xlabel or "", color=INK2, fontsize=8)
    ax.set_ylabel(ylabel or "", color=INK2, fontsize=8)


def save(fig, name, table: pd.DataFrame):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    table.to_csv(OUT / f"{name}.csv", index=False)
    plt.close(fig)
    print(f"  -> results/figures/{name}.pdf / .png / .csv")


def short(a: str) -> str:
    """Readable assay label."""
    return (a.replace("_ribozyme", "").replace("_aptamer", "").replace("_mRNA", "")
            .replace("Roberts_2023_", "Roberts ").replace("Janzen_2022_", "Janzen ")
            .replace("Kobori_2015_", "Kobori ").replace("Kobori_2016_", "Kobori ")
            .replace("Zhang_2024_", "Zhang ").replace("Zhang_2020_", "Zhang ")
            .replace("McRae_2024_", "McRae ").replace("_", " "))


# --------------------------------------------------------------------------- figure 1
def fig1():
    O = pd.read_csv(ROOT / "results/fewshot_oof_all.csv")
    T = pd.read_csv(ROOT / "results/fewshot_table_all.csv")
    Z = T[T.nu == "zero_shot"][["assay", "rho"]].rename(columns={"rho": "zero"})
    d = O[["assay", "rna_type", "rho"]].rename(columns={"rho": "few"}).merge(Z, on="assay")
    d = d.sort_values("zero").reset_index(drop=True)
    d["delta"] = d.few - d.zero

    fig, ax = plt.subplots(figsize=(6.6, 7.4))
    y = np.arange(len(d))
    # connector first, so the dots sit on top; 2px line per the mark spec
    for yi, (z, f) in enumerate(zip(d.zero, d.few)):
        ax.plot([z, f], [yi, yi], color=GRID, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(d.zero, y, s=34, color=C["blue"], zorder=3, label="zero-shot",
               edgecolor=SURFACE, linewidth=0.8)
    ax.scatter(d.few, y, s=34, color=C["orange"], zorder=3, label="few-shot (10% of the assay)",
               edgecolor=SURFACE, linewidth=0.8)
    ax.axvline(0, color=INK2, lw=0.8, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels([short(a) for a in d.assay], fontsize=7)
    ax.set_ylim(-0.8, len(d) - 0.2)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    tidy(ax, xlabel="Spearman correlation with measured fitness",
         title="Ten percent of an assay's labels improves every one of the 31 assays",
         sub=f"Paired difference +{d.delta.mean():.4f} [+0.0923, +0.2294]; "
             f"{int((d.delta > 0).sum())}/{len(d)} assays improve. Both models are scored on the "
             "same held-back 90% of each assay, so the gain comes from re-weighting the experts.")
    ax.legend(loc="upper left", ncol=1, bbox_to_anchor=(0.01, 0.995))
    # relief rule: the orange slot is sub-3:1 on white, so the five reversals carry a direct label,
    # placed to the RIGHT of the pair so it can never collide with the assay-name column
    for yi, r in d.iterrows():
        if r.zero < 0:
            ax.annotate(f"{r.zero:+.2f} → {r.few:+.2f}", (max(r.zero, r.few), yi),
                        textcoords="offset points", xytext=(8, 0), ha="left", va="center",
                        fontsize=6.5, color=INK2)
    ax.set_xlim(d.zero.min() - 0.06, d.few.max() + 0.16)
    save(fig, "fig1_fewshot", d)


# --------------------------------------------------------------------------- figure 2
def fig2():
    W = pd.read_csv(ROOT / "results/v02_within_count.csv")
    W = W[W.rna_type == "Ribozyme"]
    ours = (W.groupby(["molecule", "mutations"], as_index=False).rho.mean()
             .groupby("mutations").rho.mean())
    pub = pd.read_csv(V02 / "leaderboard_by_mutation_count.csv")
    pub = pub[pub.RNA_TYPE == "Ribozyme"].pivot_table(index="mutations", columns="model",
                                                      values="spearman")
    show = [("EVmutation", C["aqua"], "EVmutation*"), ("RNA-2Di", C["yellow"], "RNA-2Di"),
            ("evo2_40b", C["magenta"], "Evo 2 (40B)"), ("aido_rna_650m", C["green"], "AIDO.RNA (650M)"),
            ("RNAErnie", C["violet"], "RNA-ERNIE")]
    ks = list(range(1, 10))

    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.axhline(0, color=INK2, lw=0.8, zorder=2)
    for col, colour, lab in show:
        if col in pub.columns:
            ax.plot(ks, [pub[col].get(k, np.nan) for k in ks], color=colour, lw=2,
                    marker="o", ms=4.5, label=lab, zorder=3)
    ax.plot(ks, [ours.get(k, np.nan) for k in ks], color=C["blue"], lw=3.2, marker="o", ms=7,
            label="this work", zorder=5, markeredgecolor=SURFACE, markeredgewidth=1.0)

    ax.set_xticks(ks)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    tidy(ax, xlabel="number of substitutions in the variant",
         ylabel="Spearman within mutation count",
         title="On ribozymes we rank mutations better than every language model, at every count",
         sub="Variants are ranked only against others carrying the same number of substitutions, "
             "so the prior that more mutations are worse ranks nothing. RNA-2Di is a dinucleotide "
             "substitution matrix, not a language model, and it leads at most mid-range counts.")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.19))
    # placed in the empty lower-left quadrant, so the leader line crosses no series
    ax.annotate("EVmutation turns negative\npast 4 substitutions",
                xy=(8.85, pub["EVmutation"].get(9, np.nan) + 0.004), xytext=(2.3, -0.058),
                textcoords="data", ha="left", va="center", fontsize=7, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7,
                                shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=-0.06"))
    out = pd.DataFrame({"mutations": ks, "ours": [ours.get(k, np.nan) for k in ks],
                        **{c: [pub[c].get(k, np.nan) for k in ks] for c, _, _ in show
                           if c in pub.columns}})
    save(fig, "fig2_bycount", out)


# --------------------------------------------------------------------------- figure 3
def fig3():
    pub = pd.read_csv(V02 / "leaderboard_signed_3ncRNA.csv")
    OURS, LO, HI = 0.2331, 0.1657, 0.2979
    NAMES = {"EVmutation": "EVmutation*", "RNA-2Di": "RNA-2Di", "aido_rna_650m": "AIDO.RNA (650M)",
             "evo2_40b": "Evo 2 (40B)", "evo2_20b": "Evo 2 (20B)", "evo2": "Evo 2 (7B)",
             "aido_rna": "AIDO.RNA (1.6B)", "RNAErnie": "RNA-ERNIE", "rnagenesis": "RNAGenesis",
             "rinalmo": "RiNALMo", "RNA-FM": "RNA-FM",
             "evo2_1b_base": "Evo 2 (1B base)", "structrfm": "structRFM"}
    d = pd.concat([
        pub[["model", "macro_3ncRNA"]].assign(ours=False),
        pd.DataFrame([dict(model="this work", macro_3ncRNA=OURS, ours=True)]),
    ]).sort_values("macro_3ncRNA", ascending=False).head(9).reset_index(drop=True)
    d["label"] = [r.model if r.ours else NAMES.get(r.model, r.model) for r in d.itertuples()]

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y = np.arange(len(d))[::-1]
    for yi, r in zip(y, d.itertuples()):
        ax.barh(yi, r.macro_3ncRNA, height=0.62,
                color=C["blue"] if r.ours else "#c9d4e0", zorder=3)
        # ours carries an interval, so its label sits beyond the whisker rather than on it
        lx = (HI + 0.006) if r.ours else (r.macro_3ncRNA + 0.004)
        ax.text(lx, yi, f"{r.macro_3ncRNA:.4f}", va="center", fontsize=7.5,
                color=INK if r.ours else INK2,
                fontweight="bold" if r.ours else "normal")
    oy = y[d.index[d.ours][0]]
    ax.errorbar(OURS, oy, xerr=[[OURS - LO], [HI - OURS]], fmt="none", ecolor=INK,
                elinewidth=1.4, capsize=4, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels(d.label, fontsize=8)
    ax.set_xlim(0, 0.36)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    tidy(ax, xlabel="macro signed Spearman over the three ncRNA categories",
         title="Second of thirty on the published leaderboard, first among full-coverage models",
         sub="bar = point estimate; whisker = 95% cluster bootstrap over RNA family groups, "
             "stratified within type")
    note = ("*EVmutation is scored on the 59.5% of variants its alignments cover (22 of 29 "
            "assays). Our interval overlaps the three models below us, so the ranking is a point "
            "estimate; no paired test is possible, because only category-level aggregates are "
            "published for the other models.")
    ax.text(0, -0.30, "\n".join(textwrap.wrap(note, 104)), transform=ax.transAxes,
            fontsize=6.8, color=INK2, va="top")
    save(fig, "fig3_leaderboard", d.drop(columns="ours"))




# --------------------------------------------------------------------------- figure 4
def fig4():
    """What each signal adds over counting substitutions: the controlled contrast."""
    import glob
    # BENCHMARK replicates, not development: the development version of this panel implied a
    # nine-fold folding-over-Evo-2 contrast that does not replicate here (log 35.2).
    fs = sorted(glob.glob(str(ROOT / "results/fewshot_mechmix_all_seed*.csv")))
    TYPES = ["Ribozyme", "tRNA", "Aptamer"]
    mac = lambda d, c: float(np.mean([d[d.rna_type == t][c].mean() for t in TYPES
                                      if (d.rna_type == t).any()]))
    cols = ["count", "ernie_plus_count", "evo2_plus_count", "bhatt_plus_count",
            "experts8", "mechmix_fs_plus_8"]
    LAB = {"count": "mutation count alone", "ernie_plus_count": "+ RNA-ERNIE",
           "evo2_plus_count": "+ Evo 2 (40B)", "bhatt_plus_count": "+ folding ensemble",
           "experts8": "+ all eight experts", "mechmix_fs_plus_8": "+ latent-mechanism model"}
    V = {c: np.array([mac(pd.read_csv(f), c) for f in fs]) for c in cols}
    base = V["count"].mean()

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    y = np.arange(len(cols))[::-1]
    for yi, c in zip(y, cols):
        v = V[c]
        first = c == "count"
        ax.barh(yi, v.mean(), height=0.6, zorder=3,
                color="#c9d4e0" if first else (C["blue"] if c == "mechmix_fs_plus_8" else "#9fb6cf"))
        ax.plot([v.min(), v.max()], [yi, yi], color=INK, lw=1.3, zorder=5,
                solid_capstyle="butt")
        lab = f"{v.mean():.4f}" + ("" if first else f"   ({v.mean()-base:+.4f})")
        ax.text(v.max() + 0.006, yi, lab, va="center", fontsize=7.5, color=INK,
                fontweight="bold" if c == "mechmix_fs_plus_8" else "normal")
    ax.axvline(base, color=INK2, lw=0.9, ls="--", zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([LAB[c] for c in cols], fontsize=8)
    ax.set_xlim(0, 0.62)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    tidy(ax, xlabel="macro Spearman, few-shot (10% of each assay)",
         title="Counting substitutions is a strong baseline; the combined model clears it",
         sub=f"Dashed line is the mutation-count baseline, over 30 benchmark assays and "
             f"{len(fs)} independent 10%/90% splits; the black line spans the splits. Folding and "
             "Evo 2 add statistically indistinguishable amounts over it (paired +0.004, "
             "95% CI [-0.044, +0.113]); the gain comes from combining experts.")
    out = pd.DataFrame({"model": cols, "mean": [V[c].mean() for c in cols],
                        "min": [V[c].min() for c in cols], "max": [V[c].max() for c in cols],
                        "gain_over_count": [V[c].mean() - base for c in cols]})
    save(fig, "fig4_what_each_signal_adds", out)


# --------------------------------------------------------------------------- figure 5
def fig5():
    """The failures are inverted signal, and labels are worth most exactly there."""
    M = pd.read_csv(ROOT / "results/inverted_signal.csv")
    inv = M.bhatt_true < 0
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw=dict(wspace=0.32))

    ax = axes[0]
    ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0, color=INK2, lw=0.8)
    ax.scatter(M[~inv].bhatt_true, M[~inv].w_bhatt, s=34, color=C["blue"],
               edgecolor=SURFACE, linewidth=0.7, zorder=3, label="folding informative")
    ax.scatter(M[inv].bhatt_true, M[inv].w_bhatt, s=52, color=C["red"], marker="D",
               edgecolor=SURFACE, linewidth=0.7, zorder=4, label="folding inverted")
    r = M.w_bhatt.corr(M.bhatt_true, method="spearman")
    ax.grid(color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    tidy(ax, xlabel="true correlation of the folding score with fitness",
         ylabel="weight the few-shot model gives folding",
         title="The model recovers the sign", sub=f"Spearman {r:+.3f}", wrap=46)
    ax.legend(loc="upper left", fontsize=7)

    ax = axes[1]
    g = [M[inv].gain.to_numpy(), M[~inv].gain.to_numpy()]
    for i, (vals, col, lab) in enumerate([(g[0], C["red"], f"inverted\n(n={inv.sum()})"),
                                          (g[1], C["blue"], f"the rest\n(n={(~inv).sum()})")]):
        ax.bar(i, vals.mean(), width=0.52, color=col, zorder=3)
        ax.scatter(np.full(len(vals), i) + np.random.default_rng(1).uniform(-.11, .11, len(vals)),
                   vals, s=18, color=INK, alpha=.5, zorder=5, edgecolor="none")
        ax.text(i, vals.mean() + 0.018, f"{vals.mean():+.3f}", ha="center", fontsize=9,
                fontweight="bold", color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"inverted\n(n={inv.sum()})",
                                               f"the rest\n(n={(~inv).sum()})"], fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    tidy(ax, ylabel="gain from 10% of labels",
         title="Labels are worth 3x more there", wrap=46)
    save(fig, "fig5_inverted_signal", M)




# --------------------------------------------------------------------------- figure 6
def fig6():
    """What limits zero-shot prediction: an oracle ladder, measured not argued."""
    O = pd.read_csv(ROOT / "results/hier_oof_all.csv")
    T = pd.read_csv(ROOT / "results/fewshot_table_all.csv")
    F = pd.read_csv(ROOT / "results/fewshot_oof_all.csv")
    TYPES = ["Ribozyme", "tRNA", "Aptamer"]
    mac = lambda d, c: float(np.mean([d[d.rna_type == t][c].mean() for t in TYPES
                                      if (d.rna_type == t).any()]))
    Z = T[T.nu == "zero_shot"]
    steps = [
        ("our zero-shot model", mac(O, "rho"), "#c9d4e0"),
        ("+ an oracle gives each assay's sign", mac(O.assign(rho=O.rho.abs()), "rho"), C["orange"]),
        ("+ 10% of that assay's labels", mac(F, "rho"), C["blue"]),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    y = np.arange(len(steps))[::-1]
    prev = None
    for yi, (lab, v, col) in zip(y, steps):
        ax.barh(yi, v, height=0.56, color=col, zorder=3)
        txt = f"{v:.4f}" + (f"   (+{v - prev:.4f})" if prev is not None else "")
        ax.text(v + 0.006, yi, txt, va="center", fontsize=8, color=INK,
                fontweight="bold" if prev is not None else "normal")
        prev = v
    ax.set_yticks(y); ax.set_yticklabels([s[0] for s in steps], fontsize=8)
    ax.set_xlim(0, 0.52)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    tidy(ax, xlabel="macro Spearman",
         title="What limits zero-shot prediction is information, not modelling",
         sub="Knowing only the DIRECTION of our own prediction on each assay is worth +0.05 — four "
             "times what any of eight pre-registered modelling refinements achieved. Both steps "
             "need target-assay labels, which the zero-shot setting forbids by definition.")
    save(fig, "fig6_oracle_ladder",
         pd.DataFrame({"step": [s[0] for s in steps], "macro": [s[1] for s in steps]}))


if __name__ == "__main__":
    print("building figures")
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
