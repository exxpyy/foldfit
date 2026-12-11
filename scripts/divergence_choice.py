#!/usr/bin/env python3
"""Why Bhattacharyya and not KL? An empirical check on development assays.

Each nucleotide carries a categorical over n+1 outcomes (paired with each partner, or unpaired).
Those distributions are SPARSE -- most outcomes have probability exactly 0 -- so KL(variant||WT)
is infinite whenever a mutation creates a pair the wild type never forms, which is precisely the
rearrangement the hypothesis is about. This measures what each divergence actually buys.

  python scripts/divergence_choice.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd, RNA
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ASSAYS = ["Roberts_2023_hh_ribozyme", "Kobori_2015_ribozyme_tw",
          "Janzen_2022_fam1a1_ribozyme", "Domingo_2018_tRNA"]
NMAX, SEED = 500, 562


def marginals(seq: str):
    fc = RNA.fold_compound(seq); _, m = fc.mfe(); fc.exp_params_rescale(m); fc.pf()
    n = len(seq)
    P = np.zeros((n, n)); bpp = fc.bpp()
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if bpp[i][j] > 0: P[i-1, j-1] = P[j-1, i-1] = bpp[i][j]
    u = np.clip(1.0 - P.sum(1), 0.0, 1.0)
    return np.concatenate([P, u[:, None]], axis=1)      # rows = positions, cols = n+1 outcomes


def divergences(Q, W, eps):
    """Q, W: (n, n+1) rows are per-nucleotide categoricals. Returns per-molecule means."""
    bc = np.sqrt(Q * W).sum(1).mean()                   # Bhattacharyya coefficient
    dot = (Q * W).sum(1).mean()                         # plain overlap
    Qs = (Q + eps) / (Q + eps).sum(1, keepdims=True)    # smoothed, so KL is finite at all
    Ws = (W + eps) / (W + eps).sum(1, keepdims=True)
    kl = (Qs * np.log(Qs / Ws)).sum(1).mean()
    M = 0.5 * (Qs + Ws)
    js = 0.5 * ((Qs * np.log(Qs / M)).sum(1) + (Ws * np.log(Ws / M)).sum(1)).mean()
    kl_raw_inf = bool(((Q > 1e-12) & (W <= 1e-12)).any())   # would unsmoothed KL be infinite?
    return bc, dot, kl, js, kl_raw_inf


def main():
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").set_index("assay_id")
    rows, inf_count, tot = [], 0, 0
    for a in ASSAYS:
        d = pd.read_parquet(ROOT / f"data/processed/scores/{a}.parquet",
                            columns=["mutant", "n_mut", "y", "sequence"])
        d = d[np.isfinite(d.y)].reset_index(drop=True)
        if len(d) > NMAX:
            d = d.sample(NMAX, random_state=SEED).reset_index(drop=True)
        wt = str(reg.loc[a, "wt_seq"]) if "wt_seq" in reg.columns else None
        seqs = d.sequence.astype(str).str.upper().str.replace("T", "U", regex=False)
        wt = wt or seqs.iloc[0]
        W = marginals(str(wt).upper().replace("T", "U"))
        out = {k: [] for k in ("bc", "dot", "kl", "js")}
        for s in seqs:
            if len(s) != len(wt):
                for k in out: out[k].append(np.nan)
                continue
            bc, dot, kl, js, isinf = divergences(marginals(s), W, 1e-6)
            inf_count += isinf; tot += 1
            out["bc"].append(bc); out["dot"].append(dot); out["kl"].append(kl); out["js"].append(js)
        y = d.y.to_numpy(float)
        sp = lambda v, sign=1: stats.spearmanr(sign * np.asarray(v), y, nan_policy="omit").statistic
        rows.append(dict(assay=a, n=len(d),
                         bhatt=sp(out["bc"]), overlap=sp(out["dot"]),
                         neg_KL=sp(out["kl"], -1), neg_JS=sp(out["js"], -1)))
        print(f"  {a:30s} n={len(d):4d}  bhatt {rows[-1]['bhatt']:+.4f}  "
              f"overlap {rows[-1]['overlap']:+.4f}  -KL {rows[-1]['neg_KL']:+.4f}  "
              f"-JS {rows[-1]['neg_JS']:+.4f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "results/divergence_choice.csv", index=False)
    print(f"\nmean over {len(R)} assays:")
    for c in ("bhatt", "overlap", "neg_KL", "neg_JS"):
        print(f"  {c:9s} {R[c].mean():+.4f}")
    print(f"\nvariants where UNSMOOTHED KL would be infinite: {inf_count}/{tot} "
          f"({inf_count/max(tot,1):.1%})")
    print("  (the variant places probability on a pair the wild type never forms)")
    print("-> results/divergence_choice.csv")


if __name__ == "__main__":
    main()
