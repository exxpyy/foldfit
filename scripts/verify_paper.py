#!/usr/bin/env python3
"""Recompute every headline number in the report and check it against the reported value.

Runs in about a minute from a clean clone. It reads `data/verification/`, a slim per-assay table
holding only the columns the report's analyses need (fitness, mutation count, the folding score
and the covariance-model score), so no benchmark download and no refolding is required.

This verifies the ANALYSIS, not the folding. To regenerate the folding scores themselves from
sequence, see REPRODUCE.md step 2.

The expert combination here is an INDEPENDENT reimplementation -- a z-scored mean rather than the
rank-inverse-normal product of experts in scripts/combine_experts.py. It therefore reproduces the
reported values to within about 0.004 rather than exactly, which is the point: two different
implementations of the same idea agree on every reported figure. Tolerances are set accordingly.

  python scripts/verify_paper.py
"""
from __future__ import annotations
from pathlib import Path
import glob
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/verification"
TYPES = ["Ribozyme", "tRNA", "Aptamer"]
EVO2_RIBO, EVO2_MACRO = 0.1081020224381099, 0.21201389436785814
B, SEED = 5000, 562


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(x[ok], y[ok]).correlation)


def partial(x, y, z):
    """Partial Spearman of x and y given z: correlate the residuals of the ranked variables."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 5:
        return np.nan
    r = [stats.rankdata(v[ok]) for v in (x, y, z)]
    Z = np.column_stack([np.ones(ok.sum()), r[2]])
    res = [v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0] for v in r[:2]]
    return float(stats.pearsonr(*res).statistic)


def load():
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    rows = []
    for f in sorted(glob.glob(str(DATA / "*.parquet"))):
        a = Path(f).stem
        m = reg[reg.assay_id == a]
        if m.empty:
            continue
        d = pd.read_parquet(f)
        rows.append((a, m.iloc[0].rna_type, m.iloc[0].family_group, d))
    return rows


def score(rows, pool):
    """Per-assay Spearman and count-controlled Spearman for an equally weighted expert pool."""
    out = []
    for a, t, fam, d in rows:
        cols = [c for c in pool if c in d and np.isfinite(d[c]).mean() > 0.5]
        if not cols:
            continue
        z = np.column_stack([stats.zscore(d[c].to_numpy(float), nan_policy="omit")
                             for c in cols])
        p = np.nanmean(z, axis=1)
        y = d.y.to_numpy(float)
        out.append(dict(assay=a, rna_type=t, fam=fam, rho=spearman(p, y),
                        rho_p=partial(p, y, -d.n_mut.to_numpy(float))))
    return pd.DataFrame(out)


def macro(R, col):
    tm = [R[R.rna_type == t][col].mean() for t in TYPES]
    return float(np.mean([v for v in tm if pd.notna(v)]))


def check(name, got, want, tol=0.004):
    ok = abs(got - want) <= tol
    print(f"  {'PASS' if ok else 'FAIL':4s}  {name:46s} got {got:+.4f}   report {want:+.4f}")
    return ok


def main():
    if not DATA.exists():
        raise SystemExit(f"{DATA} is missing. See REPRODUCE.md.")
    rows = load()
    print(f"{len(rows)} assays from {DATA.relative_to(ROOT)}\n")
    allok = []

    print("Macro Spearman across the three RNA types")
    F, FC = score(rows, ["bhatt"]), score(rows, ["bhatt", "cm"])
    allok += [check("folding alone", macro(F, "rho"), 0.1875),
              check("folding + covariance model", macro(FC, "rho"), 0.2420),
              check("folding alone, count-controlled", macro(F, "rho_p"), 0.1182),
              check("folding + covariance, count-controlled", macro(FC, "rho_p"), 0.1591)]

    print("\nRibozymes")
    rf = F[F.rna_type == "Ribozyme"]; rfc = FC[FC.rna_type == "Ribozyme"]
    allok += [check("folding alone", rf.rho.mean(), 0.1724),
              check("folding + covariance model", rfc.rho.mean(), 0.2323)]

    print(f"\nRibozyme bootstrap ({B} resamples over family groups, seed {SEED})")
    for d, label, w_lo, w_hi, w_frac in [(rf, "folding alone", 0.0705, 0.2375, 0.915),
                                         (rfc, "folding + covariance", 0.1113, 0.3033, 0.976)]:
        rng = np.random.default_rng(SEED); g = d.fam.unique()
        bs = np.array([pd.concat([d[d.fam == x] for x in rng.choice(g, len(g))]).rho.mean()
                       for _ in range(B)])
        lo, hi = np.quantile(bs, [0.025, 0.975])
        allok += [check(f"{label}, CI lower", lo, w_lo, 0.01),
                  check(f"{label}, CI upper", hi, w_hi, 0.01),
                  check(f"{label}, fraction above Evo 2", (bs > EVO2_RIBO).mean(), w_frac, 0.02)]

    print("\nPublished comparators (fixed, from the leaderboard)")
    print(f"        Evo 2 40B ribozyme {EVO2_RIBO:.4f}   macro {EVO2_MACRO:.4f}")

    print(f"\n{sum(allok)}/{len(allok)} checks passed.")
    raise SystemExit(0 if all(allok) else 1)


if __name__ == "__main__":
    main()
