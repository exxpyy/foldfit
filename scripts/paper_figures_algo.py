#!/usr/bin/env python3
"""Algorithm figures for the report: the McCaskill decomposition and inside-outside.

  python scripts/paper_figures_algo.py
"""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np, RNA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/paper_materials/figures"; OUT.mkdir(parents=True, exist_ok=True)
INK, MUT, FOLD, DMG, OURS = "#1A1A1A", "#6B6B6B", "#1F6F8B", "#C44536", "#E8A33D"
LIGHT, SHADE = "#DCE9EE", "#F2E3CB"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})
HH = "ACCGGAUGUGCUUUCCGGUCUGAUGAGUCCGUGAGGACGAAACAG"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print("  ->", name)


def _strand(ax, n, y=0, lo=0, hi=None, color=INK, lw=1.4):
    hi = n - 1 if hi is None else hi
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=3)


def _arc(ax, i, j, h=1.0, color=FOLD, lw=1.6, ls="-", alpha=1.0, y=0):
    r = (j - i) / 2.0
    t = np.linspace(0, np.pi, 80)
    ax.plot((i + j) / 2 + r * np.cos(t), y + h * r * 0.5 * np.sin(t),
            color=color, lw=lw, ls=ls, alpha=alpha, solid_capstyle="round")


# ---------------------------------------------------------------- the recursion
def fig_recursion():
    """Q(i,j) = Q(i,j-1) + sum_k Q(i,k-1) Qb(k,j): j is unpaired, or j pairs with some k."""
    fig, ax = plt.subplots(figsize=(7.0, 1.95))
    n = 30
    ax.set_xlim(-2, 106); ax.set_ylim(-3.2, 7.2); ax.axis("off")

    def block(x0, lo, hi, label, fill=None, y=0):
        if fill:
            ax.add_patch(Rectangle((x0 + lo - .6, y - .75), hi - lo + 1.2, 1.5,
                                   facecolor=fill, edgecolor="none", zorder=1))
        _strand(ax, n, y=y, lo=x0 + lo, hi=x0 + hi)
        ax.text(x0 + (lo + hi) / 2, y - 1.9, label, ha="center", fontsize=8.5, color=INK)

    # LHS
    block(0, 0, 26, r"$Q(i,j)$", LIGHT)
    ax.text(0, 1.3, "$i$", ha="center", fontsize=8, color=MUT)
    ax.text(26, 1.3, "$j$", ha="center", fontsize=8, color=MUT)
    ax.text(31, 0, "=", fontsize=14, color=INK, ha="center", va="center")

    # case 1: j unpaired
    block(37, 0, 24, r"$Q(i,j-1)$", LIGHT)
    ax.plot([37 + 26], [0], "o", ms=5, color=DMG, zorder=4)
    ax.text(37 + 26, 1.5, "$j$ unpaired", ha="center", fontsize=7.5, color=DMG)
    _strand(ax, n, y=0, lo=37 + 24, hi=37 + 26, color=MUT, lw=1.0)
    ax.text(68, 0, "+", fontsize=14, color=INK, ha="center", va="center")

    # case 2: j pairs with k
    ax.text(73, 4.9, r"$\sum_{k}$", fontsize=11, color=INK)
    block(78, 0, 8, r"$Q(i,k\!-\!1)$", LIGHT)
    block(78, 10, 24, r"$Q_b(k,j)$", SHADE)
    _arc(ax, 78 + 10, 78 + 24, h=1.0, color=OURS, lw=2.0)
    ax.plot([78 + 10, 78 + 24], [0, 0], "o", ms=5, color=OURS, zorder=4)
    ax.text(78 + 10, -1.9 + 1.0, "", ha="center")
    ax.text(78 + 17, 4.6, "$(k,j)$ paired", ha="center", fontsize=7.5, color=OURS)
    fig.suptitle("Inside recursion: the last nucleotide is either unpaired, or paired with some $k$",
                 y=1.02, fontsize=8.5, color=INK, x=0.5)
    save(fig, "figA_recursion")


# ---------------------------------------------------------------- inside / outside
def fig_inside_outside():
    """P_ij = O_b(i,j) Q_b(i,j) / Q(1,n), drawn on a real ensemble."""
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    n = 46
    i, j = 13, 33
    ax.set_xlim(-2, n + 1); ax.set_ylim(-9.2, 8.4); ax.axis("off")

    # shaded regions
    ax.add_patch(Rectangle((i - .5, -7.4), j - i + 1, 14.6, facecolor=SHADE,
                           edgecolor="none", alpha=.55, zorder=0))
    for x0, x1 in [(-1.0, i - .5), (j + .5, n + .5)]:
        ax.add_patch(Rectangle((x0, -7.4), x1 - x0, 14.6, facecolor=LIGHT,
                               edgecolor="none", alpha=.7, zorder=0))

    _strand(ax, n, lo=0, hi=n - 1)
    # the fixed pair
    _arc(ax, i, j, h=1.25, color=OURS, lw=3.0)
    ax.plot([i, j], [0, 0], "o", ms=7, color=OURS, zorder=5)
    ax.text(i, -1.5, "$i$", ha="center", fontsize=10, color=OURS)
    ax.text(j, -1.5, "$j$", ha="center", fontsize=10, color=OURS)

    # inside structure (above, within i..j)
    for a, b in [(15, 22), (16, 21), (17, 20), (25, 31), (26, 30)]:
        _arc(ax, a, b, h=1.0, color=FOLD, lw=1.5, alpha=.85)
    # outside context (below, enclosing + disjoint)
    for a, b in [(6, 39), (7, 38)]:
        _arc(ax, a, b, h=-1.0, color=MUT, lw=1.5, alpha=.9)
    for a, b in [(1, 4), (41, 44)]:
        _arc(ax, a, b, h=-0.9, color=MUT, lw=1.4, alpha=.75)

    ax.text((i + j) / 2, 6.6, r"inside  $Q_b(i,j)$", ha="center", fontsize=9,
            color="#8A6A28", weight="bold")
    ax.text((i + j) / 2, 5.5, "every structure enclosed by the pair", ha="center",
            fontsize=7.2, color=MUT)
    ax.text(n * 0.5, -8.1, r"outside  $O_b(i,j)$", ha="center", fontsize=9,
            color="#4F4F4F", weight="bold")
    ax.text(n * 0.5, -8.95, "enclosing pairs, disjoint branches and exterior segments",
            ha="center", fontsize=7.2, color=MUT)
    ax.text(n / 2, 8.0, r"$P_{ij}(x)\;=\;O_b(i,j)\,Q_b(i,j)\,/\,Q(1,n)$",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "figB_inside_outside")


# ---------------------------------------------------------------- partner swap, real data
def marg(seq):
    fc = RNA.fold_compound(seq); _, m = fc.mfe(); fc.exp_params_rescale(m); fc.pf()
    n = len(seq); P = np.zeros((n, n)); b = fc.bpp()
    for a in range(1, n + 1):
        for c in range(a + 1, n + 1):
            if b[a][c] > 0: P[a-1, c-1] = P[c-1, a-1] = b[a][c]
    return P, np.clip(1 - P.sum(1), 0, 1)


def fig_partner_swap():
    """A real nucleotide that keeps its pairing probability but changes partner."""
    Pw, uw = marg(HH)
    Pv, uv = marg(HH[:35] + "C" + HH[36:])
    i = 28                                   # 0-based; position 29
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.15), sharey=True)
    for k, (P, u, lab, col) in enumerate([(Pw, uw, "wild type", FOLD),
                                          (Pv, uv, "G36C variant", DMG)]):
        row = np.append(P[i], u[i])
        idx = np.argsort(row)[::-1][:3]
        names = [("unpaired" if t == len(P) else f"pairs {t+1}") for t in idx]
        ax[k].bar(range(3), row[idx], 0.55, color=col)
        for b_, v in zip(range(3), row[idx]):
            ax[k].text(b_, v + .03, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(names, fontsize=7.5)
        ax[k].set_ylim(0, 1.18); ax[k].set_title(lab, fontsize=9, color=col, loc="left")
        for s in ("top", "right"): ax[k].spines[s].set_visible(False)
        for s in ("left", "bottom"): ax[k].spines[s].set_color(MUT)
        ax[k].tick_params(colors=MUT)
    ax[0].set_ylabel("probability")
    bc = float(np.sqrt(Pw[i]*Pv[i]).sum() + np.sqrt(uw[i]*uv[i]))
    tot_bc = float(np.sqrt(Pw[i].sum()*Pv[i].sum()) + np.sqrt(uw[i]*uv[i]))
    fig.suptitle(f"Nucleotide 29: total pairing probability is unchanged, the partner is not"
                 f"   |   paired/unpaired overlap {tot_bc:.3f},  partner-resolved $BC_i$ = {bc:.3f}",
                 fontsize=8.2, y=1.06, color=INK)
    save(fig, "figC_partner_swap")
    print(f"     TABLE VALUES: WT pairs 36 p={Pw[i,35]:.3f} | variant pairs 18 p={Pv[i,17]:.3f}")
    print(f"     WT unpaired {uw[i]:.3f} | variant unpaired {uv[i]:.3f}")
    print(f"     paired/unpaired BC {tot_bc:.3f}  partner-resolved BC {bc:.3f}")


if __name__ == "__main__":
    print("algorithm figures ->", OUT)
    fig_recursion(); fig_inside_outside(); fig_partner_swap()


# ---------------------------------------------------------------- plate diagram
def fig_plate():
    """Plate diagram for the spike-and-slab model that produced the reported results."""
    from matplotlib.patches import Circle, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(0, 10.6); ax.set_ylim(0, 6.3); ax.axis("off"); ax.set_aspect("equal")

    R = 0.40
    NODE_Y, PARAM_Y, CAP_Y = 2.95, 5.45, 2.18
    def latent(x, t):
        ax.add_patch(Circle((x, NODE_Y), R, facecolor="white", edgecolor=INK, lw=1.4, zorder=3))
        ax.text(x, NODE_Y, t, ha="center", va="center", fontsize=11.5, zorder=4)
    def observed(x, t):
        ax.add_patch(Circle((x, NODE_Y), R, facecolor="#C9D9E0", edgecolor=INK, lw=1.4, zorder=3))
        ax.text(x, NODE_Y, t, ha="center", va="center", fontsize=11.5, zorder=4)
    def determ(x, t):
        ax.add_patch(Rectangle((x - R, NODE_Y - R), 2*R, 2*R, facecolor=SHADE,
                               edgecolor=INK, lw=1.4, zorder=3))
        ax.text(x, NODE_Y, t, ha="center", va="center", fontsize=11.5, zorder=4)
    def param(x, t):
        ax.plot([x], [PARAM_Y], "o", ms=5.5, color=INK, zorder=4)
        ax.text(x, PARAM_Y + 0.30, t, ha="center", va="bottom", fontsize=11, zorder=4)
    def cap(x, t):
        ax.text(x, CAP_Y, t, ha="center", va="top", fontsize=7.4, color=MUT)
    def arrow(x1, y1, x2, y2, rad=0.0, color=MUT, sa=9, sb=11):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, lw=1.2, color=color, zorder=2,
                                     shrinkA=sa, shrinkB=sb,
                                     connectionstyle=f"arc3,rad={rad}"))
    def plate(x0, w, label):
        ax.add_patch(FancyBboxPatch((x0, 1.45), w, 3.00,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="none", edgecolor=MUT, lw=1.1, zorder=1))
        ax.text(x0 + 0.16, 4.28, label, ha="left", va="top", fontsize=8.3,
                color=MUT, style="italic")

    plate(0.45, 3.10, "each position $p = 1\\ldots P$")
    plate(4.70, 5.45, "each variant $v = 1\\ldots N$")

    param(1.30, r"$\pi$"); param(2.75, r"$\tau^2$")
    latent(1.30, r"$z_p$"); latent(2.75, r"$\beta_p$")
    arrow(1.30, PARAM_Y, 1.30, NODE_Y); arrow(2.75, PARAM_Y, 2.75, NODE_Y)
    cap(1.30, "acts beyond\nthe fold?"); cap(2.75, "its effect\nsize")

    observed(5.55, r"$S_v$"); determ(7.25, r"$\phi_v$"); observed(9.25, r"$y_v$")
    param(7.25, r"$\alpha$"); param(8.35, r"$h$"); param(9.25, r"$\sigma^2$")
    arrow(5.55, NODE_Y, 7.25, NODE_Y)
    arrow(7.25, PARAM_Y, 7.25, NODE_Y)
    arrow(7.25, NODE_Y, 9.25, NODE_Y)
    arrow(9.25, PARAM_Y, 9.25, NODE_Y)
    arrow(8.35, PARAM_Y, 9.08, NODE_Y + 0.28, rad=-0.22)
    cap(5.55, "folding score\n(known input)"); cap(9.25, "measured\nfitness")

    # cross-plate edges: only the mutated positions contribute, and they enter as a product
    arrow(1.30, NODE_Y, 7.00, NODE_Y + 0.34, rad=-0.30, color=OURS, sa=12, sb=10)
    arrow(2.75, NODE_Y, 7.05, NODE_Y + 0.30, rad=-0.24, color=OURS, sa=12, sb=10)
    ax.text(4.35, 5.12, r"only for $p \in M_v$, and as the product $z_p\beta_p$",
            ha="center", fontsize=8.6, color="#8A6A28", style="italic")

    ax.text(5.3, 1.02, r"$\phi_v \;=\; \alpha S_v \;+\; \sum_{p \in M_v} z_p\,\beta_p$"
                       r"$\qquad\quad y_v \sim \mathcal{N}\!\left(h(\phi_v),\,\sigma^2\right)$",
            ha="center", fontsize=11, color=INK)
    ax.text(5.3, 0.22,
            "open = latent      shaded = observed      square = deterministic      dot = parameter",
            ha="center", fontsize=7.6, color=MUT)
    save(fig, "figD_plate_spikeslab")
