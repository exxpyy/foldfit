#!/usr/bin/env python3
"""Planned cluster work item 2: how much do the physics scores move with the energy model?

DEVELOPMENT ASSAYS ONLY. This is a robustness report, not a tuning step (results/log.md,
2026-11-30, item 2): it never picks an energy model per assay, and it does not pick a global one
either. Held-out was evaluated at the pre-registered Turner 2004, 37 C (log section 12).

Two sweeps, each against the pre-registered model (Turner 2004 at 37 C, data/processed/scores):
  --sweep temperature   Turner 2004 at 25, 30, 37, 42 C   (data/processed/scores_T{25,30,42}/)
  --sweep params        Turner 2004 vs Andronescu 2007, 37 C (data/processed/scores_T37_andronescu2007/)

Outputs  results/{temperature,params}_sensitivity.csv   (assay x model x score)
         printed summary for results/log.md

Usage: python scripts/temperature_sensitivity.py [--sweep temperature|params]
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("final_eval", ROOT / "scripts/final_eval.py")
fe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fe)

PHYS = ["bhatt", "soft_0.5", "soft_1.0", "soft_2.0", "overlap", "S1", "S2", "S3", "S4"]
REF_LMS = ["lm_RNAErnie", "lm_evo2"]  # energy-model-independent, shown for scale only
BASE = "data/processed/scores"         # Turner 2004 at 37 C, the pre-registered model
SWEEPS = {  # label -> score directory; the first label is the pre-registered model
    "temperature": {"37C": BASE, "25C": f"{BASE}_T25", "30C": f"{BASE}_T30", "42C": f"{BASE}_T42"},
    "params": {"turner2004": BASE, "andronescu2007": f"{BASE}_T37_andronescu2007"},
}
ORDER = {"temperature": ["25C", "30C", "37C", "42C"], "params": ["turner2004", "andronescu2007"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="temperature", choices=list(SWEEPS))
    a = ap.parse_args()
    models, order = SWEEPS[a.sweep], ORDER[a.sweep]
    base_label = next(iter(models))

    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    reg = reg[reg.split == "dev"]  # never anything else
    rows, stab = [], []
    for _, r in reg.iterrows():
        base = pd.read_parquet(ROOT / BASE / f"{r.assay_id}.parquet")
        base = base.replace([np.inf, -np.inf], np.nan)
        for label in order:
            p = ROOT / models[label] / f"{r.assay_id}.parquet"
            if not p.exists():
                print(f"  missing: {label} {r.assay_id}")
                continue
            d = pd.read_parquet(p).replace([np.inf, -np.inf], np.nan)
            assert len(d) == len(base) and (d.mutant.values == base.mutant.values).all(), (label, r.assay_id)
            y = d.y.to_numpy(float)
            cnt = -d.n_mut.to_numpy(float)
            row = {"assay_id": r.assay_id, "rna_type": r.rna_type, "model": label, "n": len(d)}
            for s in PHYS + REF_LMS:
                v = d[s].to_numpy(float)
                if np.isfinite(v).sum() < 10:
                    row[s] = row[s + "__p"] = np.nan
                    continue
                row[s] = stats.spearmanr(v, y, nan_policy="omit").correlation
                row[s + "__p"] = fe.partial_spearman(v, y, cnt)
            row["primary_given_evo2"] = fe.partial_spearman(
                d.bhatt.to_numpy(float), y, d.lm_evo2.to_numpy(float))
            row["incompatible"] = float(d.incompatible.mean())
            rows.append(row)
            if label != base_label:  # how much does the score itself change, variant by variant?
                stab.append({"assay_id": r.assay_id, "model": label, **{
                    s: stats.spearmanr(d[s], base[s], nan_policy="omit").correlation for s in PHYS}})
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / f"results/{a.sweep}_sensitivity.csv", index=False)
    S = pd.DataFrame(stab)
    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v: .3f}"
    print(f"assays per model: {D.groupby('model').assay_id.nunique().reindex(order).to_dict()}\n")

    def table(cols, suffix=""):
        M = pd.DataFrame({s: {m: fe.macro(D[D.model == m], s + suffix) for m in order} for s in cols}).T
        M["range"] = M.max(axis=1) - M.min(axis=1)
        return M

    # 1. leaderboard macro per score per model
    print("=== macro signed Spearman (mean within type, macro over types) ===")
    print(table(PHYS + REF_LMS).to_string(float_format=fmt))
    print("\n=== same, count-controlled (partial Spearman given n_mut) ===")
    print(table(PHYS, "__p").to_string(float_format=fmt))
    rz = D[D.rna_type == "Ribozyme"]
    R = rz.groupby("model")[PHYS + REF_LMS].mean().T[order]
    print(f"\n=== ribozymes only ({rz.assay_id.nunique()} assays), mean signed Spearman ===")
    print(R.to_string(float_format=fmt))

    # 2. per-assay movement of the primary score
    W = D.pivot(index="assay_id", columns="model", values="bhatt")[order]
    W["range"] = W.max(axis=1) - W.min(axis=1)
    W["sign_flip"] = np.sign(W[order]).nunique(axis=1) > 1
    W = W.join(reg.set_index("assay_id")[["rna_type", "n_variants"]]).sort_values("range", ascending=False)
    print("\n=== bhatt per assay across models (sorted by range) ===")
    print(W.to_string(float_format=fmt))
    for s in PHYS:
        P = D.pivot(index="assay_id", columns="model", values=s)
        rg = P.max(axis=1) - P.min(axis=1)
        flips = int((np.sign(P).nunique(axis=1) > 1).sum())
        print(f"  {s:9s} per-assay range: median {rg.median():.3f}, max {rg.max():.3f} "
              f"({rg.idxmax()}), sign changes {flips}")
    inc = D.pivot(index="assay_id", columns="model", values="incompatible")[order]
    print(f"\n  structurally incompatible fraction (S2), median over assays: "
          f"{inc.median().round(3).to_dict()}")

    # 3. the pre-registered primary test, recomputed under each model (same seed each time)
    print("\n=== primary test under each model (bootstrap over assays within type) ===")
    for m in order:
        Dm = D[D.model == m]
        rng = np.random.default_rng(fe.SEED)
        out = []
        for b in fe.STABILITY:
            o, ci, _ = fe.boot_diff(Dm, "bhatt", b, rng)
            out.append(f"bhatt-{b} {o:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
        o, ci = fe.boot_one(Dm, "primary_given_evo2", rng)
        pos = int((Dm.primary_given_evo2 > 0).sum())
        out.append(f"given Evo2 {o:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] {pos}/{len(Dm)}")
        print(f"  {m:>14s}  " + "   ".join(out))

    # 4. stability of the scores themselves
    print(f"\n=== variant-level Spearman between the score under each model and under {base_label} "
          "(median over assays [min]) ===")
    for m in order:
        if m == base_label:
            continue
        Sm = S[S.model == m]
        print(f"  {m:>14s}  " + "  ".join(f"{s} {Sm[s].median():.3f} [{Sm[s].min():.3f}]" for s in PHYS))


if __name__ == "__main__":
    main()
