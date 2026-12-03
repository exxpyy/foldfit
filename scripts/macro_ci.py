#!/usr/bin/env python3
"""Confidence interval for one model's leaderboard macro, by cluster bootstrap over RNA family
groups (PREREG Amendment 2 H-bis clustering, Amendment 6 AC).

Why a one-sample interval. The paired comparison we would prefer -- our per-assay Spearman minus
Evo 2 40B's, bootstrapped -- is impossible: RNAGym publishes only type means for its leaderboard
models, and the per-variant predictions (marks.hms.harvard.edu) are unreachable. So instead we put
an interval on our own macro and ask where the published constant falls relative to it.

What this does and does not license. It treats the published 0.2120 as a fixed number, which
ignores (a) its own sampling error over the same 31 assays and (b) the pairing, which would cancel
the assay-difficulty variance that dominates here. A paired test on the same assays would
therefore be both more powerful and more correct; this is the conservative substitute available.
Read it as "our macro's interval lies above / spans the published value", never as a p-value for
the difference.

Resampling unit: the family group (15 of them over 31 assays), the same clustering as every other
interval in this project. Within a resample the macro is recomputed exactly as the leaderboard
does: mean within RNA type, then mean of the type means present.

  python scripts/macro_ci.py results/hier_oof_all.csv --ref 0.2120 --label evo2_40b
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["Ribozyme", "tRNA", "Aptamer"]
SEED, B = 562, 20000


def macro(d: pd.DataFrame, col: str) -> float:
    tm = [d[d.rna_type == t][col].mean() for t in TYPES]
    tm = [v for v in tm if pd.notna(v)]
    return float(np.mean(tm)) if tm else np.nan


def boot(d: pd.DataFrame, col: str, rng, stratified: bool = False) -> np.ndarray:
    """Cluster bootstrap of the macro.

    Unstratified resamples the 15 family groups as one pool, which is what every other interval in
    this project does. For the macro it has a defect worth naming: RNAGym has a single tRNA family
    group, so a resample that omits it turns the macro into a two-type average and the sampling
    distribution picks up variance that has nothing to do with model quality.

    Stratified resamples family groups WITHIN each RNA type, so all three type means always exist
    and are each estimated from their own groups. A type with one group then contributes no
    variance -- correct, because with one cluster there is nothing to resample, and the alternative
    (pretending it might vanish) is worse. This is the right interval for a stratified statistic,
    and it is the one to quote for the macro.
    """
    parts = {g: d[d.fam == g] for g in d.fam.unique()}
    if stratified:
        by_type = {t: d[d.rna_type == t].fam.unique() for t in TYPES}
        by_type = {t: g for t, g in by_type.items() if len(g)}
    out = np.empty(B)
    for i in range(B):
        if stratified:
            pick = np.concatenate([rng.choice(g, len(g)) for g in by_type.values()])
        else:
            pick = rng.choice(list(parts), len(parts))
        out[i] = macro(pd.concat([parts[g] for g in pick]), col)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof", help="a per-assay CSV with columns assay, rna_type, fam, rho, rho_p")
    ap.add_argument("--ref", type=float, default=0.2120)
    ap.add_argument("--label", default="evo2_40b")
    ap.add_argument("--ribozyme-ref", type=float, default=0.1081)
    a = ap.parse_args()
    d = pd.read_csv(a.oof if Path(a.oof).is_absolute() else ROOT / a.oof)
    rng = np.random.default_rng(SEED)
    print(f"{a.oof}: {d.assay.nunique()} assays, {d.fam.nunique()} family groups, "
          f"{B} cluster resamples, seed {SEED}\n")
    for col, lab in [("rho", "signed Spearman"), ("rho_p", "count-controlled")]:
        obs = macro(d, col)
        for strat in (False, True):
            bs = boot(d, col, rng, strat)
            lo, hi = np.quantile(bs, [0.025, 0.975])
            tag = "groups within type" if strat else "groups pooled    "
            print(f"macro ({lab}), {tag}: {obs:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
            if col == "rho":
                frac = float((bs > a.ref).mean())
                print(f"    published {a.label} = {a.ref:.4f}: "
                      f"{'BELOW the interval' if lo > a.ref else 'inside the interval'}; "
                      f"{frac:.1%} of resamples exceed it")
    # ribozymes alone: the 26-assay category, no type weighting
    rz = d[d.rna_type == "Ribozyme"]
    groups = rz.fam.unique()
    parts = {g: rz[rz.fam == g] for g in groups}
    bs = np.array([pd.concat([parts[g] for g in rng.choice(groups, len(groups))]).rho.mean()
                   for _ in range(B)])
    lo, hi = np.quantile(bs, [0.025, 0.975])
    print(f"\nribozymes only ({rz.assay.nunique()} assays, {len(groups)} groups): "
          f"{rz.rho.mean():.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    print(f"  published {a.label} ribozyme = {a.ribozyme_ref:.4f}: "
          f"{'BELOW the interval' if lo > a.ribozyme_ref else 'inside the interval'}; "
          f"{float((bs > a.ribozyme_ref).mean()):.1%} of resamples exceed it")


if __name__ == "__main__":
    main()
