#!/usr/bin/env python3
"""The few-shot adaptation setting (PREREG Amendment 7).

A pre-declared random 10% of each assay's variants is the adaptation set; everything is scored on
the remaining 90%. Each assay gets a posterior over its expert weights whose prior mean is the
out-of-fold global weight vector of Amendment 6 AA:

    w_a ~ N(mu_g, nu^2 I),   y_z = X w_a + noise   ->   w_a = (G_a + I/nu^2)^-1 (b_a + mu_g/nu^2)

with G_a, b_a the Gram matrices of the ADAPTATION set only, and mu_g fitted by the AA procedure on
the family groups other than a's. nu = 0 returns the zero-shot model exactly; nu -> infinity is an
unregularised fit on 10% of the data. nu is chosen out of fold over family groups, never per assay.

Spearman is invariant to monotone transformations, so a fitted per-assay readout cannot change the
metric: any gain here comes from reweighting the experts, which is the point of the test.

  python scripts/fewshot.py --split dev
  python scripts/fewshot.py --split all
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def _mod(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ce = _mod("ce", "scripts/combine_experts.py")
lb = _mod("lb", "scripts/leaderboard.py")
hl = _mod("hl", "scripts/hier_leaderboard.py")

POOL = hl.POOL
TYPES = ce.TYPES
NUS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
FRAC, SEED, B = 0.10, 562, 5000


def split_assay(assay: str, n: int, seed: int = SEED):
    """The pre-declared adaptation/evaluation split: 10% / 90%, fixed per assay.

    The per-assay offset uses a STABLE digest, not Python's builtin hash(): str hashing is
    randomized per process (PYTHONHASHSEED), so seeding the generator with hash(assay) silently
    produced a different split on every run and the split was not reproducible at all. Caught
    2026-12-04 when two runs of an unchanged model disagreed in the third decimal.
    """
    off = int(hashlib.md5(assay.encode()).hexdigest()[:8], 16) % 100_000
    rng = np.random.default_rng(seed + off)
    idx = rng.permutation(n)
    k = max(int(round(FRAC * n)), 10)
    a = np.zeros(n, bool)
    a[idx[:k]] = True
    return a


def adapt(G_a: np.ndarray, b_a: np.ndarray, mu: np.ndarray, nu: float) -> np.ndarray:
    """Posterior mean of the per-assay weights (Amendment 7 AH)."""
    k = len(mu)
    return np.linalg.solve(G_a + np.eye(k) / nu ** 2, b_a + mu / nu ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "dev"])
    a = ap.parse_args()
    A = ce.load(a.split, POOL)
    A["fam"] = A["fam"].astype(str)
    meta = A.groupby("assay").agg(rna_type=("rna_type", "first"), fam=("fam", "first"),
                                  split=("split", "first"))
    assays = list(meta.index)
    print(f"{len(assays)} assays, {meta.fam.nunique()} family groups, {len(A):,} variants; "
          f"adaptation fraction {FRAC:.0%}, seed {SEED}", flush=True)

    # ---- per assay: the fixed split, the adaptation Gram, and the evaluation arrays
    G_full = hl.grams(A)                      # full-data Grams, for the zero-shot mu_g
    pack = {}
    for x in assays:
        d = A[A.assay == x].reset_index(drop=True)
        X = np.nan_to_num(ce.X_of(d, POOL))
        y = d.y.to_numpy(float)
        ok = np.isfinite(y)
        ad = split_assay(x, len(d)) & ok
        ev = (~ad) & ok
        y_ad = ce.rint(y[ad])                 # transformed within the adaptation set only
        w = 1.0 / max(ad.sum(), 1)
        pack[x] = dict(G=w * (X[ad].T @ X[ad]), b=w * (X[ad].T @ y_ad),
                       Xe=X[ev], ye=y[ev], ne=-d.n_mut.to_numpy(float)[ev],
                       n_ad=int(ad.sum()), n_ev=int(ev.sum()))
    print("  adaptation sizes: " + ", ".join(f"{pack[x]['n_ad']}" for x in assays[:8]) + " ...",
          flush=True)

    # ---- mu_g: the Amendment 6 AA fit on the other family groups (zero-shot, out of fold)
    groups = sorted(meta.fam.unique())
    mu = {}
    for g in groups:
        tr = [x for x in assays if G_full[x]["fam"] != g]
        best = None
        for lam in hl.LAMS:
            inner = []
            for h in sorted({G_full[x]["fam"] for x in tr}):
                itr = [x for x in tr if G_full[x]["fam"] != h]
                th = hl.fit(G_full, itr, lam)
                for x in [x for x in tr if G_full[x]["fam"] == h]:
                    d = A[A.assay == x]
                    inner.append(dict(rna_type=G_full[x]["rna_type"],
                                      rho=ce.spearman(hl.predict(d, th), d.y.to_numpy(float))))
            m = lb.macro_of(pd.DataFrame(inner), "rho")
            if best is None or m > best[1]:
                best = (lam, m)
        th = hl.fit(G_full, tr, best[0])
        mu[g] = {t: hl.weights_for(th, dict(rna_type=t, pattern="cm"), POOL, False) for t in TYPES}
        print(f"  mu[{g:34s}] lambda {best[0]}", flush=True)

    # ---- every assay x every nu, scored on its own 90% (independent of the outer fold)
    rows = []
    for x in assays:
        p, m = pack[x], meta.loc[x]
        mg = mu[m.fam][m.rna_type]
        zs = p["Xe"] @ mg
        rows.append(dict(assay=x, rna_type=m.rna_type, fam=m.fam, split=m.split, nu="zero_shot",
                         rho=ce.spearman(zs, p["ye"]), rho_p=ce.partial(zs, p["ye"], p["ne"])))
        for nu in NUS:
            w = adapt(p["G"], p["b"], mg, nu)
            pr = p["Xe"] @ w
            rows.append(dict(assay=x, rna_type=m.rna_type, fam=m.fam, split=m.split, nu=str(nu),
                             rho=ce.spearman(pr, p["ye"]), rho_p=ce.partial(pr, p["ye"], p["ne"]),
                             **{f"w_{e}": v for e, v in zip(POOL, w)}))
        for e in POOL:                        # each single expert, on the same 90%
            col = POOL.index(e)
            rows.append(dict(assay=x, rna_type=m.rna_type, fam=m.fam, split=m.split, nu=f"expert:{e}",
                             rho=ce.spearman(p["Xe"][:, col], p["ye"]),
                             rho_p=ce.partial(p["Xe"][:, col], p["ye"], p["ne"])))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / f"results/fewshot_table_{a.split}.csv", index=False)

    # ---- nu chosen out of fold, then the out-of-fold few-shot result
    oof, picks = [], []
    for g in groups:
        tr = T[(T.fam != g) & T.nu.isin([str(v) for v in NUS])]
        sc = tr.groupby("nu").apply(lambda d: lb.macro_of(d, "rho"), include_groups=False).dropna()
        nu = sc.idxmax()
        picks.append(dict(fam=g, nu=float(nu), inner_macro=float(sc.max())))
        oof.append(T[(T.fam == g) & (T.nu == nu)])
    O = pd.concat(oof, ignore_index=True)
    Z = T[T.nu == "zero_shot"]
    O.to_csv(ROOT / f"results/fewshot_oof_{a.split}.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== nu chosen out of fold ===")
    print(pd.DataFrame(picks).to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    summ = [dict(model="few-shot (10%), nu out of fold",
                 **{t: O[O.rna_type == t].rho.mean() for t in TYPES},
                 macro=lb.macro_of(O, "rho"), macro_cc=lb.macro_of(O, "rho_p")),
            dict(model="zero-shot (same 90% evaluation sets)",
                 **{t: Z[Z.rna_type == t].rho.mean() for t in TYPES},
                 macro=lb.macro_of(Z, "rho"), macro_cc=lb.macro_of(Z, "rho_p"))]
    for e in POOL:
        d = T[T.nu == f"expert:{e}"]
        summ.append(dict(model=f"  {e} alone", **{t: d[d.rna_type == t].rho.mean() for t in TYPES},
                         macro=lb.macro_of(d, "rho"), macro_cc=lb.macro_of(d, "rho_p")))
    print("\n=== all scored on the same 90% evaluation sets (NOT comparable to zero-shot tables) ===")
    print(pd.DataFrame(summ).to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    print("\n=== PRIMARY (Amendment 7 AI.1): few-shot minus zero-shot ===")
    rng = np.random.default_rng(SEED)
    for sub, lab in [(None, f"all {O.assay.nunique()} assays"), ("Ribozyme", "ribozymes")]:
        o = O if sub is None else O[O.rna_type == sub]
        z = Z if sub is None else Z[Z.rna_type == sub]
        d = pd.DataFrame(dict(rna_type=o.set_index("assay").rna_type,
                              fam=o.set_index("assay").fam,
                              d=o.set_index("assay").rho - z.set_index("assay").rho)).dropna()
        ug = d.fam.unique()
        bs = []
        for _ in range(B):
            r = pd.concat([d[d.fam == q] for q in rng.choice(ug, len(ug))])
            tm = [r[r.rna_type == t].d.mean() for t in TYPES]
            bs.append(np.mean([v for v in tm if pd.notna(v)]) if sub is None else r.d.mean())
        lo, hi = np.quantile(bs, [0.025, 0.975])
        print(f"  {lab:22s} {d.d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  wins "
              f"{int((d.d > 0).sum())}/{len(d)}  Wilcoxon p {stats.wilcoxon(d.d).pvalue:.4f}"
              f"  {'excludes 0' if lo > 0 or hi < 0 else ''}")

    print("\n=== AI.3: adapted weights on the five assays the zero-shot model fails (log 19) ===")
    fails = ["Janzen_2022_fam31_ribozyme", "Tome_2014_GFP_aptamer", "Pitt_2010_ribozyme",
             "Janzen_2022_fam1a1_ribozyme", "Janzen_2022_fam1b1_ribozyme"]
    cols = ["assay", "nu", "rho"] + [f"w_{e}" for e in POOL]
    f = O[O.assay.isin(fails)][cols].merge(
        Z[["assay", "rho"]].rename(columns={"rho": "rho_zero_shot"}), on="assay")
    if len(f):
        print(f.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    (ROOT / f"results/fewshot_picks_{a.split}.json").write_text(
        json.dumps(dict(pool=POOL, nus=NUS, frac=FRAC, seed=SEED, picks=picks), indent=1,
                   default=float))
    print(f"\n-> results/fewshot_oof_{a.split}.csv, fewshot_table_{a.split}.csv")


if __name__ == "__main__":
    main()
