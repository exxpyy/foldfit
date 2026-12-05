#!/usr/bin/env python3
"""PREREG Amendment 14 BC: does ensemble-coupled epistasis earn a place in the pool?

Three nested pools, all evaluated with the Amendment 6 AA nested leave-one-family-group-out
procedure on development assays only:

    base          the eight experts                              (threshold 0.2853)
    + break       adds the first-order pairing-disruption term
    + break+comp  adds the second-order compensatory term, which is the actual claim

The registered switch-off is `+ break` versus `+ break + comp`: `break` largely restates what bhatt
already measures, so only the comparison against it tells us whether epistasis carries anything.

  python scripts/eval_coupling.py --split dev
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mod(n, r):
    s = importlib.util.spec_from_file_location(n, ROOT / r)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


ce = _mod("ce", "scripts/combine_experts.py")
lb = _mod("lb", "scripts/leaderboard.py")
hl = _mod("hl", "scripts/hier_leaderboard.py")
TYPES = ce.TYPES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "all"])
    a = ap.parse_args()
    A = ce.load(a.split, hl.POOL)
    A["fam"] = A["fam"].astype(str)
    extra = []
    for assay in A.assay.unique():
        c = pd.read_parquet(ROOT / f"data/processed/coupling_scores/{assay}.parquet")
        c["assay"] = assay
        extra.append(c)
    E = pd.concat(extra, ignore_index=True)
    n0 = len(A)
    A = A.merge(E, on=["assay", "mutant"], how="left")
    assert len(A) == n0
    for col in ("pair_break", "pair_comp"):
        A[col + "_z"] = A.groupby("assay")[col].transform(
            lambda v: pd.Series(ce.rint(v.to_numpy(float)), index=v.index))
    print(f"{A.assay.nunique()} assays, {len(A):,} variants; "
          f"compensatory term non-zero on {float((A.pair_comp > 0).mean()):.1%} of variants\n",
          flush=True)

    meta = A.groupby("assay").agg(rna_type=("rna_type", "first"), fam=("fam", "first"))
    res = {}
    for pool, tag in [(hl.POOL, "base: 8 experts"),
                      (hl.POOL + ["pair_break"], "+ break"),
                      (hl.POOL + ["pair_break", "pair_comp"], "+ break + comp")]:
        G = hl.grams(A, pool)
        out = []
        for g in sorted(meta.fam.unique()):
            tr = [x for x in meta.index if G[x]["fam"] != g]
            best = None
            for lam in hl.LAMS:
                inner = []
                for h in sorted({G[x]["fam"] for x in tr}):
                    itr = [x for x in tr if G[x]["fam"] != h]
                    th = hl.fit(G, itr, lam, pool)
                    for x in [x for x in tr if G[x]["fam"] == h]:
                        d = A[A.assay == x]
                        inner.append(dict(rna_type=G[x]["rna_type"],
                                          rho=ce.spearman(hl.predict(d, th, pool, G[x]),
                                                          d.y.to_numpy(float))))
                m = lb.macro_of(pd.DataFrame(inner), "rho")
                if best is None or m > best[1]:
                    best = (lam, m)
            th = hl.fit(G, tr, best[0], pool)
            for x in [x for x in meta.index if G[x]["fam"] == g]:
                d = A[A.assay == x]
                out.append(dict(assay=x, rna_type=G[x]["rna_type"], fam=g,
                                rho=ce.spearman(hl.predict(d, th, pool, G[x]),
                                                d.y.to_numpy(float))))
        O = pd.DataFrame(out); res[tag] = O
        w = hl.weights_for(hl.fit(G, list(meta.index), 0.01, pool),
                           dict(rna_type="Ribozyme", pattern="cm"), pool)
        print(f"  {tag:20s} macro {lb.macro_of(O, 'rho'):+.4f}")
        print(f"     weights " + "  ".join(f"{e} {v:+.3f}" for e, v in zip(pool, w)
                                           if e.startswith("pair") or e in ("bhatt", "cm")))
    b, br, bc = (lb.macro_of(res[k], "rho") for k in
                 ("base: 8 experts", "+ break", "+ break + comp"))
    d = res["+ break + comp"].set_index("assay").rho - res["+ break"].set_index("assay").rho
    print(f"\n=== PREREG Amendment 14 BC ===")
    print(f"  base {b:+.4f}   + break {br:+.4f} ({br-b:+.4f})   + break + comp {bc:+.4f} ({bc-br:+.4f} over break)")
    print(f"  the registered switch-off is comp vs break: {bc-br:+.4f}, "
          f"improves {int((d > 0).sum())}/{len(d)} assays")
    ok = bc > 0.2853 and bc > br
    print(f"  -> {'ACCEPTED' if ok else 'DECLINED'} (needs > 0.2853 and > the break-only pool; "
          "no tolerance under 0.01)")
    res["+ break + comp"].to_csv(ROOT / f"results/coupling_{a.split}.csv", index=False)


if __name__ == "__main__":
    main()
