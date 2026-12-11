#!/usr/bin/env python3
"""The ribozyme bootstrap reported in the paper.

One-sample family-group cluster bootstrap of our ribozyme Spearman against the fixed published
Evo 2 40B value. It is one-sample, not paired, because only per-type aggregates are published for
Evo 2 -- there are no per-assay Evo 2 40B scores to pair against.

  python scripts/paper_bootstrap.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVO2_40B_RIBOZYME = 0.1081020224381099      # data/raw/leaderboard_signed_3ncRNA.csv
B, SEED = 5000, 562
POOLS = [("bhatt", "folding alone"), ("bhatt,cm", "folding + covariance model")]


def main():
    T = pd.read_csv(ROOT / "results/leaderboard_candidates_all.csv")
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")[["assay_id", "family_group"]]
    rows = []
    for sub, label in POOLS:
        d = (T[(T.subset == sub) & (T.scheme == "equal") & (T.rna_type == "Ribozyme")]
             .merge(reg, left_on="assay", right_on="assay_id"))
        groups = d.family_group.unique()
        rng = np.random.default_rng(SEED)
        bs = np.array([pd.concat([d[d.family_group == g] for g in
                                  rng.choice(groups, len(groups))]).rho.mean()
                       for _ in range(B)])
        lo, hi = np.quantile(bs, [0.025, 0.975])
        above = float((bs > EVO2_40B_RIBOZYME).mean())
        rows.append(dict(pool=sub, label=label, n_assays=d.assay.nunique(),
                         n_family_groups=len(groups), observed=d.rho.mean(),
                         ci_lo=lo, ci_hi=hi, frac_above_evo2=above))
        print(f"  {label:28s} {d.rho.mean():.4f}  95% CI [{lo:.4f}, {hi:.4f}]  "
              f"{above:.1%} of resamples above Evo 2's {EVO2_40B_RIBOZYME:.4f}  "
              f"({d.assay.nunique()} assays, {len(groups)} family groups)")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/paper_bootstrap.csv", index=False)
    print(f"\n  {B} resamples, seed {SEED}. One-sample against a fixed published value, "
          f"not a paired test.")
    print("-> results/paper_bootstrap.csv")


if __name__ == "__main__":
    main()
