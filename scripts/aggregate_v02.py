#!/usr/bin/env python3
"""Re-aggregate the frozen out-of-fold model under RNAGym v0.2's protocol (PREREG Amendment 10).

Amendment 10 was committed before this script produced a single number. Nothing here refits a model
or rescores a variant: the out-of-fold procedure of Amendment 6 AA is re-run verbatim so that the
per-VARIANT predictions are available (only per-assay Spearman was saved in `hier_oof_all.csv`), and
the first thing the script does is check that it reproduces those saved per-assay values. Everything
after that is aggregation.

Three outputs, all reported regardless of which favours us (Amendment 10 AP):

  1. v0.1.1 aggregation: 31 assays, mean within RNA type, mean of three type means. Comparator
     evo2_40b = 0.2120.
  2. v0.2 aggregation: the 29 assays of v0.2's reference sheet, assays sharing a MOLECULE_ID averaged
     first, then molecules within category, then the three categories. Comparators in
     data/raw/rnagym_v02/leaderboard_signed_3ncRNA.csv.
  3. Within-mutation-count, in v0.2's exact form: Spearman among variants with the same number of
     mutations within an assay, counts with >= 30 variants and non-constant fitness, molecules
     averaged first, counts never averaged together. Compared against
     data/raw/rnagym_v02/leaderboard_by_mutation_count.csv.

  python scripts/aggregate_v02.py
"""
from __future__ import annotations

import argparse
import importlib.util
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

POOL, TYPES = hl.POOL, ce.TYPES
SEED, B = 562, 20000
V02 = ROOT / "data/raw/rnagym_v02"
MIN_COUNT_N = 30          # v0.2: counts with at least 30 variants
DROPPED = ["Beck_2022_ribozyme", "Kobori_2016_osa_ribozyme"]


def oof_predictions() -> pd.DataFrame:
    """Amendment 6 AA, re-run verbatim, keeping per-variant predictions."""
    A = ce.load("all", POOL)
    A["fam"] = A["fam"].astype(str)
    meta = A.groupby("assay").agg(rna_type=("rna_type", "first"), fam=("fam", "first"))
    G = hl.grams(A)
    out = []
    for g in sorted(meta.fam.unique()):
        tr = [x for x in meta.index if G[x]["fam"] != g]
        best = None
        for lam in hl.LAMS:                                  # inner leave-one-family-group-out
            inner = []
            for h in sorted({G[x]["fam"] for x in tr}):
                itr = [x for x in tr if G[x]["fam"] != h]
                th = hl.fit(G, itr, lam)
                for x in [x for x in tr if G[x]["fam"] == h]:
                    d = A[A.assay == x]
                    inner.append(dict(rna_type=G[x]["rna_type"],
                                      rho=ce.spearman(hl.predict(d, th), d.y.to_numpy(float))))
            m = lb.macro_of(pd.DataFrame(inner), "rho")
            if best is None or m > best[1]:
                best = (lam, m)
        th = hl.fit(G, tr, best[0])
        for x in [x for x in meta.index if G[x]["fam"] == g]:
            d = A[A.assay == x]
            out.append(pd.DataFrame(dict(
                assay=x, rna_type=G[x]["rna_type"], fam=g, pred=hl.predict(d, th),
                y=d.y.to_numpy(float), n_mut=d.n_mut.to_numpy(float))))
        print(f"  fold {g:34s} lambda {best[0]}", flush=True)
    return pd.concat(out, ignore_index=True)


def per_assay(P: pd.DataFrame) -> pd.DataFrame:
    r = []
    for x, d in P.groupby("assay"):
        r.append(dict(assay=x, rna_type=d.rna_type.iloc[0], fam=d.fam.iloc[0],
                      rho=ce.spearman(d.pred.to_numpy(), d.y.to_numpy()),
                      rho_p=ce.partial(d.pred.to_numpy(), d.y.to_numpy(), -d.n_mut.to_numpy())))
    return pd.DataFrame(r)


def macro_v011(d: pd.DataFrame, col="rho") -> float:
    """31 assays: mean within type, mean of the three type means."""
    return float(np.mean([d[d.rna_type == t][col].mean() for t in TYPES
                          if (d.rna_type == t).any()]))


def macro_v02(d: pd.DataFrame, col="rho") -> float:
    """29 assays: molecules averaged first, then categories, then the three categories."""
    mol = d.groupby(["molecule", "rna_type"], as_index=False)[col].mean()
    return float(np.mean([mol[mol.rna_type == t][col].mean() for t in TYPES
                          if (mol.rna_type == t).any()]))


def boot(d: pd.DataFrame, fn, col="rho", rng=None) -> tuple[float, float]:
    """Cluster bootstrap over family groups, stratified within RNA type (Amendment 2 H-bis)."""
    rng = rng or np.random.default_rng(SEED)
    by_type = {t: sorted(d[d.rna_type == t].fam.unique()) for t in TYPES}
    vals = []
    for _ in range(B):
        parts = []
        for t, gs in by_type.items():
            if not gs:
                continue
            for q in rng.choice(gs, len(gs)):
                parts.append(d[(d.rna_type == t) & (d.fam == q)])
        v = fn(pd.concat(parts), col)
        if np.isfinite(v):
            vals.append(v)
    return tuple(np.quantile(vals, [0.025, 0.975]))


def within_count(P: pd.DataFrame, mol: dict) -> pd.DataFrame:
    """v0.2's by-mutation-count form: rank only variants sharing a mutation count."""
    r = []
    for (x, k), d in P.groupby(["assay", "n_mut"]):
        y = d.y.to_numpy()
        if len(d) < MIN_COUNT_N or np.nanstd(y) == 0 or len(np.unique(y[np.isfinite(y)])) < 2:
            continue
        r.append(dict(assay=x, rna_type=d.rna_type.iloc[0], molecule=mol[x],
                      mutations=int(k), n=len(d),
                      rho=ce.spearman(d.pred.to_numpy(), y)))
    return pd.DataFrame(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-check", action="store_true")
    a = ap.parse_args()

    ref = pd.read_csv(V02 / "reference_sheet_final.csv")
    ref = ref[ref.RNA_TYPE.isin(TYPES)]
    mol = dict(zip(ref.DMS_ID, ref.MOLECULE_ID))
    print(f"v0.2 reference sheet: {len(ref)} ncRNA assays, {ref.MOLECULE_ID.nunique()} molecules")

    print("\n=== re-running the Amendment 6 AA out-of-fold procedure (predictions per variant) ===")
    P = oof_predictions()
    A31 = per_assay(P)

    # the reproduction check: these per-assay values must match what log 17 published
    old = pd.read_csv(ROOT / "results/hier_oof_all.csv")[["assay", "rho", "rho_p"]]
    chk = A31.merge(old, on="assay", suffixes=("", "_saved"))
    dmax = float((chk.rho - chk.rho_saved).abs().max())
    pmax = float((chk.rho_p - chk.rho_p_saved).abs().max())
    print(f"\nreproduction of results/hier_oof_all.csv: max |drho| {dmax:.2e}, "
          f"max |drho_p| {pmax:.2e} over {len(chk)} assays")
    if not a.skip_check:
        assert dmax < 1e-9 and pmax < 1e-9, "did NOT reproduce the frozen out-of-fold numbers"
    print(f"v0.1.1 macro reproduced: {macro_v011(A31):.4f} (log 17 published 0.2444)")

    rng = np.random.default_rng(SEED)
    print("\n" + "=" * 78)
    print("1. v0.1.1 AGGREGATION (as pre-registered): 31 assays, type means")
    print("=" * 78)
    for col, lab in [("rho", "signed Spearman "), ("rho_p", "count-controlled")]:
        lo, hi = boot(A31, macro_v011, col, np.random.default_rng(SEED))
        print(f"  {lab}  macro {macro_v011(A31, col):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              + "  ".join(f"{t} {A31[A31.rna_type == t][col].mean():+.4f}" for t in TYPES))
    print("  comparator evo2_40b (v0.1.1) = 0.2120")

    print("\n" + "=" * 78)
    print("2. v0.2 AGGREGATION: 29 assays, molecules averaged first, then categories")
    print("=" * 78)
    A29 = A31[~A31.assay.isin(DROPPED)].copy()
    A29["molecule"] = A29.assay.map(mol)
    assert A29.molecule.notna().all(), sorted(A29[A29.molecule.isna()].assay)
    print(f"  dropped: {', '.join(DROPPED)}")
    for m, d in A29.groupby("molecule"):
        if len(d) > 1:
            print(f"  averaged within molecule {m}: "
                  + ", ".join(f"{r.assay} {r.rho:+.4f}" for r in d.itertuples())
                  + f"  ->  {d.rho.mean():+.4f}")
    print(f"  {len(A29)} assays, {A29.molecule.nunique()} molecules")
    for col, lab in [("rho", "signed Spearman "), ("rho_p", "count-controlled")]:
        lo, hi = boot(A29, macro_v02, col, np.random.default_rng(SEED))
        mo = A29.groupby(["molecule", "rna_type"], as_index=False)[col].mean()
        print(f"  {lab}  macro {macro_v02(A29, col):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              + "  ".join(f"{t} {mo[mo.rna_type == t][col].mean():+.4f}" for t in TYPES))

    pub = pd.read_csv(V02 / "leaderboard_signed_3ncRNA.csv")
    ours = macro_v02(A29)
    lo, hi = boot(A29, macro_v02, "rho", np.random.default_rng(SEED))
    print("\n  against the published v0.2 table (ours inserted by rank):")
    rows = pd.concat([pub.assign(src="published"),
                      pd.DataFrame([dict(model="** FOLD-FIT (ours) **", Ribozyme=np.nan,
                                         tRNA=np.nan, Aptamer=np.nan, macro_3ncRNA=ours,
                                         src="ours")])]).sort_values("macro_3ncRNA", ascending=False)
    for i, r in enumerate(rows.itertuples(), 1):
        if i <= 8 or r.src == "ours":
            print(f"   {i:2d}. {r.model:28s} {r.macro_3ncRNA:+.4f}")
    beat = pub[pub.macro_3ncRNA > ours].model.tolist()
    print(f"\n  models above us on the v0.2 macro: {beat if beat else 'none'}")
    print(f"  our 95% CI [{lo:+.4f}, {hi:+.4f}] vs RNA-2Di 0.2165, AIDO.RNA-650M 0.2109, "
          f"evo2_40b 0.2053 (the best full-coverage models)")
    print("  NOTE EVmutation's 0.3034 is computed on the 59.5% of variants it covers "
          "(Amendment 10 AO).")

    print("\n" + "=" * 78)
    print("3. WITHIN MUTATION COUNT (v0.2's form): counts never averaged together")
    print("=" * 78)
    W = within_count(P[~P.assay.isin(DROPPED)], mol)
    W.to_csv(ROOT / "results/v02_within_count.csv", index=False)
    pub_c = pd.read_csv(V02 / "leaderboard_by_mutation_count.csv")
    for t in TYPES:
        w = W[W.rna_type == t]
        if not len(w):
            continue
        permol = w.groupby(["molecule", "mutations"], as_index=False).rho.mean()
        tab = permol.groupby("mutations").agg(ours=("rho", "mean"), molecules=("rho", "size"))
        p = pub_c[(pub_c.RNA_TYPE == t)].pivot_table(index="mutations", columns="model",
                                                     values="spearman")
        keep = [c for c in ["EVmutation", "RNA-2Di", "evo2_40b", "aido_rna_650m", "RNAErnie"]
                if c in p.columns]
        j = tab.join(p[keep], how="left")
        print(f"\n  {t} (ours vs published, by mutation count):")
        print(j.to_string(float_format=lambda v: f"{v: .3f}"))

    A31.to_csv(ROOT / "results/v02_per_assay.csv", index=False)
    print("\n-> results/v02_per_assay.csv, results/v02_within_count.csv")


if __name__ == "__main__":
    main()
