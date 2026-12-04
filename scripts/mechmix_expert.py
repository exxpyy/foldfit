#!/usr/bin/env python3
"""Amendment 12 AW: does MechMix-ZS earn a place as a ninth expert?

The accept criterion is not the standalone score: it is whether adding MechMix-ZS to the Amendment
6 AA pool raises the development macro above 0.2853. The expert column has to be built out of fold,
or the hierarchical fit would see each assay's own labels through the mechanism score. So the
column is produced by a leave-one-family-group-out pass -- every variant's MechMix-ZS score comes
from a model fitted without its own family -- and only then entered into the usual nested fit.

Reuses the lambda_w already chosen out of fold in results/mechmix_zs_picks_dev.json, so no selection
happens twice.

  python scripts/mechmix_expert.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mod(name, rel):
    s = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ce = _mod("ce", "scripts/combine_experts.py")
lb = _mod("lb", "scripts/leaderboard.py")
hl = _mod("hl", "scripts/hier_leaderboard.py")
mz = _mod("mz", "scripts/mechmix_zs.py")

POOL9 = hl.POOL + ["mechmix_zs"]
TYPES = ce.TYPES


def oof_expert(packs, picks):
    """Out-of-fold MechMix-ZS score for every variant."""
    lam_of = {p["fam"]: p["lam_w"] for p in picks}
    out = []
    for g in sorted({p["fam"] for p in packs.values()}):
        tr = [x for x in packs if packs[x]["fam"] != g]
        w, b = mz.fit(packs, tr, lam_of[g])
        for x in [x for x in packs if packs[x]["fam"] == g]:
            p = packs[x]
            out.append(pd.DataFrame(dict(assay=x, mutant=p["mutant"],
                                         mechmix_zs=mz.score(p, w, b))))
        print(f"  out-of-fold column for {g}", flush=True)
    return pd.concat(out, ignore_index=True)


def main():
    packs = mz.load("dev")
    picks = json.loads((ROOT / "results/mechmix_zs_picks_dev.json").read_text())
    print(f"{len(packs)} development assays; building the out-of-fold expert column", flush=True)
    E = oof_expert(packs, picks)

    A = ce.load("dev", hl.POOL)
    A["fam"] = A["fam"].astype(str)
    n0 = len(A)
    A = A.merge(E, on=["assay", "mutant"], how="left")
    assert len(A) == n0, (len(A), n0)
    print(f"  merged: {A.mechmix_zs.notna().mean():.1%} of variants have the new expert")
    A["mechmix_zs_z"] = A.groupby("assay").mechmix_zs.transform(
        lambda v: pd.Series(ce.rint(v.to_numpy(float)), index=v.index))

    meta = A.groupby("assay").agg(rna_type=("rna_type", "first"), fam=("fam", "first"))
    rows = {}
    for pool, tag in [(hl.POOL, "8 experts (Amendment 6 AA)"), (POOL9, "9 experts (+ MechMix-ZS)")]:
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
                out.append(dict(assay=x, rna_type=G[x]["rna_type"], fam=g,
                                rho=ce.spearman(pr, d.y.to_numpy(float)),
                                rho_p=ce.partial(pr, d.y.to_numpy(float),
                                                 -d.n_mut.to_numpy(float))))
        O = pd.DataFrame(out)
        rows[tag] = O
        w = hl.weights_for(hl.fit(G, list(meta.index), 0.01, pool),
                           dict(rna_type="Ribozyme", pattern="cm"), pool)
        print(f"\n{tag}: macro {lb.macro_of(O, 'rho'):+.4f}  "
              f"count-controlled {lb.macro_of(O, 'rho_p'):+.4f}")
        print("   weights " + "  ".join(f"{e} {v:+.3f}" for e, v in zip(pool, w)))

    base, nine = rows["8 experts (Amendment 6 AA)"], rows["9 experts (+ MechMix-ZS)"]
    nine.to_csv(ROOT / "results/mechmix_expert_dev.csv", index=False)
    d = nine.set_index("assay").rho - base.set_index("assay").rho
    m8, m9 = lb.macro_of(base, "rho"), lb.macro_of(nine, "rho")
    print(f"\n=== ACCEPT TEST (PREREG Amendment 12 AW) ===")
    print(f"  8 experts {m8:+.4f}   9 experts {m9:+.4f}   difference {m9 - m8:+.4f}")
    print(f"  per assay: mean {d.mean():+.4f}, improves {int((d > 0).sum())}/{len(d)}")
    print(f"  -> {'ACCEPTED' if m9 > 0.2853 else 'DECLINED'} "
          f"(threshold 0.2853; no tolerance, and a gap under 0.01 is unresolved)")
    print("-> results/mechmix_expert_dev.csv")


if __name__ == "__main__":
    main()
