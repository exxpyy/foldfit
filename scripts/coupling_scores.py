#!/usr/bin/env python3
"""Ensemble-coupled epistasis: Potts-like couplings taken from the Boltzmann ensemble
(PREREG Amendment 14, Approach 2).

Every expert in the pool is additive over positions, yet 99.4% of benchmark variants carry two or
more substitutions. The models ahead of us all have a pairwise term -- EVmutation is a Potts model
whose couplings J_ij are fitted to an MSA. Those couplings need homologs, which is why EVmutation
scores none of the six assays without an alignment.

The folding ensemble supplies a coupling matrix for free: the wild type's base-pair probability
matrix P_ij, a posterior marginal of the same Boltzmann distribution every other score uses. For a
variant mutated at positions M:

    break = sum_{(i,j): i in M or j in M}  P_ij * 1[ wild-type pair canonical, variant pair not ]
    comp  = sum_{(i,j): i in M and j in M} P_ij * 1[ variant pair canonical, and a single
                                                     mutation at either position alone would have
                                                     broken it ]

`break` is first order and largely restates what bhatt measures. `comp` is second order and is the
novel term: it fires only when two mutated positions pair with each other and jointly keep the pair
canonical -- a compensatory double mutant, the epistasis signal EVmutation gets from covariation.
Both use the wild-type ensemble only and never touch fitness.

  python scripts/coupling_scores.py --split dev --workers 16
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import RNA  # noqa: E402

from foldfit.physics import pair_marginals  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANON = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
MUT = re.compile(r"^([ACGU])(\d+)([ACGU])$")
PMIN = 0.01          # ignore pairs the ensemble barely populates


def wt_pairs(wt: str, pmin: float = PMIN):
    """Wild-type base-pair probabilities above a floor, as (i, j, P_ij)."""
    fc = RNA.fold_compound(wt)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    P, _ = pair_marginals(fc, len(wt))
    i, j = np.nonzero(P > pmin)
    return [(int(a), int(b), float(P[a, b])) for a, b in zip(i, j) if a < b]


def score_assay(wt: str, mutants: np.ndarray) -> pd.DataFrame:
    pairs = wt_pairs(wt)
    by_pos: dict[int, list] = {}
    for i, j, p in pairs:
        by_pos.setdefault(i, []).append((j, p, "i"))
        by_pos.setdefault(j, []).append((i, p, "j"))
    brk = np.zeros(len(mutants)); cmp_ = np.zeros(len(mutants))
    for n, m in enumerate(mutants):
        sub = {}
        for tok in str(m).split(","):
            g = MUT.match(tok.strip())
            if g:
                p0 = int(g.group(2)) - 1
                if 0 <= p0 < len(wt) and wt[p0] == g.group(1):
                    sub[p0] = g.group(3)
        if not sub:
            continue
        seen = set()
        for pos in sub:
            for other, pij, _ in by_pos.get(pos, ()):
                key = (min(pos, other), max(pos, other))
                if key in seen:
                    continue
                seen.add(key)
                a, b = key
                wt_pair = (wt[a], wt[b])
                v_pair = (sub.get(a, wt[a]), sub.get(b, wt[b]))
                if wt_pair not in CANON:
                    continue
                if v_pair not in CANON:
                    brk[n] += pij
                elif a in sub and b in sub:
                    # both ends moved and the pair is still canonical. Count it only if a single
                    # mutation at either end on its own would have broken the pair, which is what
                    # makes it compensatory rather than two independently tolerated changes.
                    half_a = (sub[a], wt[b]) not in CANON
                    half_b = (wt[a], sub[b]) not in CANON
                    if half_a or half_b:
                        cmp_[n] += pij
    # oriented so that higher is predicted fitter, like every other score in the project
    return pd.DataFrame({"pair_break": -brk, "pair_comp": cmp_})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "all"])
    a = ap.parse_args()
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    if a.split != "all":
        reg = reg[reg.split == a.split]
    ref = pd.read_parquet(ROOT / "data/raw/rnagym/fitness_prediction/reference_sheet_final.parquet"
                          ).set_index("dms_id")
    out = ROOT / "data/processed/coupling_scores"
    out.mkdir(parents=True, exist_ok=True)
    for r in reg.itertuples():
        f = out / f"{r.assay_id}.parquet"
        if f.exists():
            print(f"  {r.assay_id:32s} cached", flush=True)
            continue
        wt = ref.loc[r.assay_id, "raw_construct_seq"].upper().replace("T", "U")
        src = pd.read_parquet(ROOT / f"data/processed/scores/{r.assay_id}.parquet",
                              columns=["mutant"])
        d = score_assay(wt, src.mutant.to_numpy())
        d["mutant"] = src.mutant.to_numpy()
        d.to_parquet(f, index=False)
        nz = int((d.pair_comp > 0).sum())
        print(f"  {r.assay_id:32s} {len(d):7,d} variants  "
              f"compensatory in {nz:6,d} ({nz/max(len(d),1):5.1%})", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
