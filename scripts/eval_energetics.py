#!/usr/bin/env python3
"""PREREG Amendment 5: evaluate Approach 3 (learned functional-ensemble energetics).

Scores, each signed so that higher = predicted fitter, compared with y by Spearman per assay:
  soft_learned  score_{theta_hat, gamma_hat}(x) - score(wt)        Approach 3
  soft_turner   score_{0, gamma_hat}(x) - score(wt)                switch-off: Turner 2004, same gamma
  soft_1.0      Foundation soft score (theta = 0, gamma = 1)
  bhatt         the pre-registered primary score
  poe_equal     Amendment 4 product of experts (bhatt, cm, RNA-ERNIE), equal weights
  poe_learned   the same product with soft_learned as the folding expert in place of bhatt
  lm_evo2, lm_RNAErnie

Where soft_learned and soft_turner come from:
  dev       leave-one-family-group-out fits (scores_energetics/logo_<group>/): every dev assay is
            scored by a theta that never saw its family group -- the honest dev estimate
  held-out  the frozen all-dev fit (configs/energetics.json -> scores_energetics/energetics/)
  all       dev from the LOGO fits, held-out from the frozen fit: every assay is predicted by a
            theta fit without its family group (exploratory, beside the leaderboard)

  python scripts/eval_energetics.py --split dev
  python scripts/eval_energetics.py --split held-out --one-shot   # once (Amendment 5); refuses a rerun
  python scripts/eval_energetics.py --split all
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("ce", ROOT / "scripts/combine_experts.py")
ce = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ce)
_s = importlib.util.spec_from_file_location("ec", ROOT / "scripts/eval_combined.py")
ec = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ec)

BASE = ["bhatt", "soft_1.0", "cm", "lm_RNAErnie", "lm_evo2"]
NEW = ["soft_learned", "soft_turner"]
MODELS = ["soft_learned", "soft_turner", "soft_1.0", "bhatt", "poe_learned", "poe_equal",
          "lm_evo2", "lm_RNAErnie"]
SEED = 562


def safe(group: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in group)


def energetics_file(assay: str, split: str, group: str) -> Path:
    tag = "energetics" if split == "held-out" else f"logo_{safe(group)}"
    return ROOT / f"data/processed/scores_energetics/{tag}/{assay}.parquet"


def load(split: str, allow_missing: bool) -> pd.DataFrame:
    A = ce.load(split, BASE)
    parts = []
    for (assay, sp, fam), d in A.groupby(["assay", "split", "fam"], sort=False):
        f = energetics_file(assay, sp, fam)
        if not f.exists():
            if allow_missing:
                print(f"  [missing] {f.relative_to(ROOT)}: {assay} left out")
                continue
            raise SystemExit(f"missing {f}")
        e = pd.read_parquet(f)
        assert len(e) == len(d) and (e.mutant.to_numpy() == d.mutant.to_numpy()).all(), assay
        d = d.copy()
        for c in NEW:
            d[c] = e[c].to_numpy()
            d[c + "_z"] = ce.rint(d[c])
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def per_assay(A: pd.DataFrame) -> pd.DataFrame:
    z = lambda cols: A[[c + "_z" for c in cols]].to_numpy()
    preds = {"poe_equal": ce.poe(z(["bhatt", "cm", "lm_RNAErnie"]), np.ones(3)),
             "poe_learned": ce.poe(z(["soft_learned", "cm", "lm_RNAErnie"]), np.ones(3))}
    for c in ["soft_learned", "soft_turner", "soft_1.0", "bhatt", "lm_evo2", "lm_RNAErnie"]:
        preds[c] = A[c].to_numpy(float)
    rows = []
    for name, p in preds.items():
        rows += ce.score_assays(A, p, name)
    R = pd.DataFrame(rows)
    R["split"] = R.assay.map(A.groupby("assay").split.first())
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "held-out", "all"])
    ap.add_argument("--one-shot", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="dev only: skip unscored assays")
    a = ap.parse_args()
    out = ROOT / f"results/energetics_{a.split}.csv"
    if a.split == "held-out":
        if not a.one_shot:
            raise SystemExit("held-out is evaluated once under Amendment 5: pass --one-shot")
        if out.exists():
            raise SystemExit(f"{out} exists: the held-out Approach 3 evaluation has already happened")
    A = load(a.split, a.allow_missing and a.split == "dev")
    R = per_assay(A)
    R.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    f3 = lambda v: f"{v: .3f}"

    S = pd.DataFrame({m: {**{t: R[(R.model == m) & (R.rna_type == t)].rho.mean() for t in ce.TYPES},
                          "macro": ce.macro(R[R.model == m]),
                          "macro_count_controlled": ce.macro(R[R.model == m], "rho_p"),
                          "ribozyme_count_controlled":
                              R[(R.model == m) & (R.rna_type == "Ribozyme")].rho_p.mean()}
                      for m in MODELS}).T
    src = {"dev": "leave-one-family-group-out fits", "held-out": "frozen all-dev fit",
           "all": "dev: LOGO fits; held-out: frozen fit"}[a.split]
    print(f"=== {a.split} ({R.assay.nunique()} assays; Approach 3 scores from {src}) ===")
    print(S.to_string(float_format=lambda v: f"{v: .4f}"))
    print("\n=== per assay (signed Spearman) ===")
    print(R.pivot(index="assay", columns="model", values="rho")[MODELS].to_string(float_format=f3))

    rng = np.random.default_rng(SEED)
    rz = R[R.rna_type == "Ribozyme"]
    tests = [("soft_learned", "soft_turner"), ("soft_learned", "soft_1.0"), ("soft_learned", "bhatt"),
             ("soft_learned", "lm_evo2"), ("soft_learned", "lm_RNAErnie"), ("poe_learned", "poe_equal")]
    for sub, lab in [(rz, f"ribozymes ({rz.assay.nunique()} assays)"), (R, f"all {R.assay.nunique()} assays")]:
        print(f"\n=== {lab}: mean difference, family-group cluster bootstrap 95% CI "
              f"(B = {ec.B}), wins, Wilcoxon ===")
        for col, cl in [("rho", "raw"), ("rho_p", "count-controlled")]:
            print(f"  [{cl}]")
            for m1, m2 in tests:
                o, ci, w, n, p = ec.cluster_diff(sub, m1, m2, col, rng)
                print(f"    {m1:12s} - {m2:12s} {o:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]  wins {w}/{n}  "
                      f"Wilcoxon p {p:.4f}  {'excludes 0' if ci[0] > 0 or ci[1] < 0 else ''}")

    if a.split == "all":
        lb = pd.read_csv(ROOT / "data/raw/leaderboard_signed_3ncRNA.csv")
        names = {"poe_learned": "FOLD-FIT poe_learned (ours)", "poe_equal": "FOLD-FIT poe_equal (ours)",
                 "soft_learned": "FOLD-FIT soft_learned (ours)", "bhatt": "FOLD-FIT bhatt (ours)"}
        ours = S.loc[list(names), ["Ribozyme", "tRNA", "Aptamer", "macro"]].rename(index=names)
        ours = ours.rename(columns={"macro": "macro_3ncRNA"}).reset_index(names="model")
        T = pd.concat([ours, lb]).sort_values("macro_3ncRNA", ascending=False)
        print("\n=== EXPLORATORY: all 31 assays beside the published RNAGym leaderboard (v0.1.1) ===")
        print(T.to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
