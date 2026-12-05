#!/usr/bin/env python3
"""How much do the six pretrained language models actually contribute? (development only)

An ensemble that takes six published language models as inputs invites the charge of being a
pipeline rather than a contribution. This ablation answers it with a number: the identical
hierarchical fit, out of fold, over nested expert pools. Development assays only; the headline
model of log 17/23 is unchanged whatever this shows -- it is reported for interpretation, not to
select a different model.

  python scripts/ablate_lms.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _m(n, r):
    s = importlib.util.spec_from_file_location(n, ROOT / r)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


ce = _m("ce", "scripts/combine_experts.py")
lb = _m("lb", "scripts/leaderboard.py")
hl = _m("hl", "scripts/hier_leaderboard.py")
TYPES = ce.TYPES
LMS = ["lm_evo2", "lm_RNAErnie", "lm_NT", "lm_evo1.5", "lm_evo1", "lm_GenSLM"]

POOLS = [
    (["bhatt"], "folding only (bhatt)"),
    (["bhatt", "cm"], "folding + covariance model  <- no language model"),
    (LMS, "the six language models only"),
    (["bhatt"] + LMS, "folding + language models"),
    (hl.POOL, "all eight (the published model)"),
]


def run(A, meta, pool):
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
            pr = hl.predict(d, th, pool, G[x])
            out.append(dict(assay=x, rna_type=G[x]["rna_type"],
                            rho=ce.spearman(pr, d.y.to_numpy(float)),
                            rho_p=ce.partial(pr, d.y.to_numpy(float),
                                             -d.n_mut.to_numpy(float))))
    return pd.DataFrame(out)


def main():
    A = ce.load("dev", hl.POOL)
    A["fam"] = A["fam"].astype(str)
    meta = A.groupby("assay").agg(rna_type=("rna_type", "first"), fam=("fam", "first"))
    print(f"{len(meta)} development assays, out-of-fold over "
          f"{meta.fam.nunique()} family groups\n")
    print(f"{'expert pool':46s} {'macro':>8s} {'count-controlled':>18s}")
    rows = []
    for pool, lab in POOLS:
        O = run(A, meta, pool)
        rows.append(dict(pool=lab, k=len(pool), macro=lb.macro_of(O, "rho"),
                         macro_cc=lb.macro_of(O, "rho_p")))
        print(f"  {lab:44s} {rows[-1]['macro']:+8.4f} {rows[-1]['macro_cc']:+18.4f}")
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "results/ablate_lms.csv", index=False)
    full = D[D.pool.str.startswith("all eight")].macro.iloc[0]
    nolm = D[D.pool.str.startswith("folding + covariance")].macro.iloc[0]
    lmonly = D[D.pool.str.startswith("the six")].macro.iloc[0]
    print(f"\n  six language models add {full - nolm:+.4f} on top of folding + covariance model")
    print(f"  the language models alone reach {lmonly:+.4f}")
    print("-> results/ablate_lms.csv")


if __name__ == "__main__":
    main()
