#!/usr/bin/env python3
"""The one-bit hypothesis: how many measurements does it take to buy the sign? (PREREG Amendment 15)

Section 29 showed that the assays this model fails are assays where the folding signal is
*inverted*, not absent, and section 30 priced that: an oracle giving only the SIGN of our own
prediction on each assay is worth +0.0524 macro, four times any of nine pre-registered modelling
refinements. If one bit per assay is the binding constraint, the usual 10% few-shot protocol --
often thousands of measurements -- is an expensive way to buy it.

This measures the exchange rate. For each assay and each budget n, draw n measured variants, use
them ONLY to choose a sign, apply that sign to the frozen zero-shot prediction, and score on the
variants that were not drawn. Nothing is refitted at any budget.

  python scripts/one_bit.py
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [5, 10, 20, 50, 100, 200]
REPLICATES = 20
SEED = 562


def _mod(n, r):
    s = importlib.util.spec_from_file_location(n, ROOT / r)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


ce = _mod("ce", "scripts/combine_experts.py")
lb = _mod("lb", "scripts/leaderboard.py")
TYPES = ce.TYPES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results/pervariant_8exp_all.parquet",
                    help="frozen out-of-fold per-variant predictions of Amendment 6 AA")
    a = ap.parse_args()
    P = pd.read_parquet(ROOT / a.pred)
    assays = sorted(P.assay.unique())
    print(f"{len(assays)} assays, {len(P):,} variants; budgets {BUDGETS}, "
          f"{REPLICATES} replicate draws, seed {SEED}\n", flush=True)

    rows = []
    for ai, assay in enumerate(assays):
        d = P[P.assay == assay]
        y = d.y.to_numpy(float)
        pr = d.pred.to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(pr)
        y, pr = y[ok], pr[ok]
        n_tot = len(y)
        rna = d.rna_type.iloc[0]
        rng = np.random.default_rng(SEED + ai)
        full = ce.spearman(pr, y)                       # the sign oracle uses this
        for n in BUDGETS:
            if n_tot <= n + 30:
                continue
            for rep in range(REPLICATES):
                idx = rng.choice(n_tot, n, replace=False)
                mask = np.zeros(n_tot, bool); mask[idx] = True
                s_hat = ce.spearman(pr[mask], y[mask])
                sign = 1.0 if (not np.isfinite(s_hat) or s_hat >= 0) else -1.0
                # Amendment 16: flip only when the evidence for a negative correlation is strong.
                # Fisher transform, approximately standard normal under rho = 0; flip iff the
                # posterior P(rho < 0) exceeds 0.9, i.e. z < -1.2816. One fixed threshold.
                if n >= 5 and np.isfinite(s_hat) and abs(s_hat) < 1:
                    z = np.arctanh(s_hat) * np.sqrt(n - 3)
                    gated = -1.0 if z < -1.2815515655446004 else 1.0
                else:
                    gated = 1.0
                ev = ~mask
                rows.append(dict(assay=assay, rna_type=rna, n=n, rep=rep,
                                 s_hat=s_hat, full_rho=full,
                                 sign=sign, correct=float(sign == np.sign(full) or full == 0),
                                 gated=gated,
                                 rho_flip=ce.spearman(sign * pr[ev], y[ev]),
                                 rho_gated=ce.spearman(gated * pr[ev], y[ev]),
                                 rho_noflip=ce.spearman(pr[ev], y[ev]),
                                 rho_oracle=ce.spearman(np.sign(full) * pr[ev], y[ev])))
        print(f"  {assay:32s} n={n_tot:7,d}  full rho {full:+.3f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "results/one_bit.csv", index=False)

    print("\n=== macro by labelling budget (mean over replicate draws) ===")
    print(f"{'n':>5s} {'no flip':>9s} {'bare sign':>10s} {'GATED':>10s} {'oracle':>9s} "
          f"{'bare %':>8s} {'gated %':>8s} {'gated worst':>12s}")
    base = ora = None
    for n in BUDGETS:
        s = R[R.n == n]
        if not len(s):
            continue
        per_rep = s.groupby("rep").apply(
            lambda g: pd.Series(dict(f=lb.macro_of(g, "rho_flip"),
                                     gated_m=lb.macro_of(g, "rho_gated"),
                                     nf=lb.macro_of(g, "rho_noflip"),
                                     o=lb.macro_of(g, "rho_oracle"))), include_groups=False)
        nf, f, gt, o = per_rep.nf.mean(), per_rep.f.mean(), per_rep.gated_m.mean(), per_rep.o.mean()
        base, ora = nf, o
        cl = lambda v: (v - nf) / (o - nf) if o > nf else np.nan
        print(f"{n:5d} {nf:+9.4f} {f:+10.4f} {gt:+10.4f} {o:+9.4f} "
              f"{cl(f):7.0%} {cl(gt):8.0%} {per_rep.gated_m.min():+12.4f}")
    print(f"\n  (the oracle row is the ceiling: the same flip chosen with full knowledge)")
    print("-> results/one_bit.csv")


if __name__ == "__main__":
    main()
