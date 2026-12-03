#!/usr/bin/env python3
"""PREREG Amendment 4: evaluate the frozen combined model (product of experts).

  --split held-out --one-shot   the post-hoc one-shot test (Amendment 4 R); refuses a second run
  --split all                   the exploratory 31-assay leaderboard number (Amendment 4 S)
  --split dev                   sanity check (must reproduce results/combine_experts_dev.csv)

Writes results/combined_<split>.csv (per assay x model) and prints the report.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("ce", ROOT / "scripts/combine_experts.py")
ce = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ce)

LMS = ["lm_evo2", "lm_RNAErnie", "lm_NT", "lm_evo1.5", "lm_evo1", "lm_GenSLM"]
SEED, B = 562, 5000


def per_assay(split: str) -> pd.DataFrame:
    cfg = json.loads((ROOT / "configs/combine_experts.json").read_text())
    assert cfg["experts"] == ce.EXPERTS
    theta = np.array(cfg["theta"])
    cols = list(dict.fromkeys(ce.EXPERTS + LMS))
    A = ce.load(split, cols)
    X = ce.X_of(A)
    preds = {"poe_equal": ce.poe(X, np.ones(len(ce.EXPERTS)))}
    fa = np.full(len(A), np.nan)
    for a, idx in A.groupby("assay").indices.items():
        fa[idx] = ce.poe(X[idx], ce.fa_weights(X[idx]))
    preds["poe_fa"] = fa
    preds["poe_hier"] = ce.hier_predict(A, theta)
    for c in cols:
        preds[c] = A[c + "_z"].to_numpy()
    rows = []
    for name, p in preds.items():
        rows += ce.score_assays(A, p, name)
    R = pd.DataFrame(rows)
    split_of = A.groupby("assay").split.first()
    R["split"] = R.assay.map(split_of)
    return R


def cluster_diff(R, m1, m2, col="rho", rng=None):
    """Nine-ribozyme (or any) mean difference; bootstrap over family groups."""
    P = R.pivot(index="assay", columns="model", values=col)
    fam = R.groupby("assay").fam.first()
    d = (P[m1] - P[m2]).dropna()
    groups = fam.loc[d.index]
    ug = groups.unique()
    bs = []
    for _ in range(B):
        pick = rng.choice(ug, len(ug))
        bs.append(np.concatenate([d[groups == g].to_numpy() for g in pick]).mean())
    w = stats.wilcoxon(d).pvalue if (d != 0).any() else np.nan
    return d.mean(), np.quantile(bs, [0.025, 0.975]), int((d > 0).sum()), len(d), w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "held-out", "all"])
    ap.add_argument("--one-shot", action="store_true")
    a = ap.parse_args()
    out = ROOT / f"results/combined_{a.split}.csv"
    if a.split == "held-out":
        if not a.one_shot:
            raise SystemExit("held-out is evaluated once under Amendment 4: pass --one-shot")
        if out.exists():
            raise SystemExit(f"{out} exists: the held-out combined-model run has already happened")
    R = per_assay(a.split)
    R.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    models = ["poe_equal", "poe_hier", "poe_fa"] + ce.EXPERTS + [m for m in LMS if m not in ce.EXPERTS]
    f3 = lambda v: f"{v: .3f}"

    S = pd.DataFrame({m: {**{t: R[(R.model == m) & (R.rna_type == t)].rho.mean() for t in ce.TYPES},
                          "macro": ce.macro(R[R.model == m]),
                          "macro_count_controlled": ce.macro(R[R.model == m], "rho_p")}
                      for m in models}).T
    print(f"=== {a.split}: leaderboard metric (signed Spearman, mean within type, mean of type means) ===")
    print(S.to_string(float_format=lambda v: f"{v: .4f}"))
    print("\n=== per assay ===")
    print(R.pivot(index="assay", columns="model", values="rho")[models].to_string(float_format=f3))

    if a.split in ("held-out", "dev"):
        rng = np.random.default_rng(SEED)
        rz = R[R.rna_type == "Ribozyme"]
        print(f"\n=== ribozymes ({rz.assay.nunique()} assays): mean difference, family-group "
              "cluster bootstrap 95% CI, wins, Wilcoxon ===")
        for col, lab in [("rho", "raw"), ("rho_p", "count-controlled")]:
            print(f"  [{lab}]")
            for m2 in ["lm_RNAErnie", "lm_evo2", "bhatt", "cm"]:
                o, ci, w, n, p = cluster_diff(rz, "poe_equal", m2, col, rng)
                print(f"    poe_equal - {m2:12s} {o:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]  "
                      f"wins {w}/{n}  Wilcoxon p {p:.4f}  {'excludes 0' if ci[0] > 0 or ci[1] < 0 else ''}")

    if a.split == "all":
        lb = pd.read_csv(ROOT / "data/raw/leaderboard_signed_3ncRNA.csv")
        ours = S.loc[["poe_equal", "bhatt"], ["Ribozyme", "tRNA", "Aptamer", "macro"]].rename(
            index={"poe_equal": "FOLD-FIT poe_equal (ours)", "bhatt": "FOLD-FIT bhatt (ours)"})
        ours = ours.rename(columns={"macro": "macro_3ncRNA"}).reset_index(names="model")
        T = pd.concat([ours, lb]).sort_values("macro_3ncRNA", ascending=False)
        print("\n=== EXPLORATORY: all 31 assays beside the published RNAGym leaderboard (v0.1.1) ===")
        print(T.to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
