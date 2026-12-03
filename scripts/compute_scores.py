"""Foundation: per-variant physics (S1-S4, soft), PSSM and published LM scores.

Variants scored per assay: all singles and doubles, plus a seeded random sample of up to
--max-higher higher-order variants (seed 562). Pass --max-higher 0 for ALL variants, which is
what the RNAGym leaderboard metric requires (it scores every variant in each assay).

Output: data/processed/scores/<assay>.parquet  (default energy model: Turner 2004 at 37 C)
        data/processed/scores_T<T>[_<params>]/<assay>.parquet  (any other energy model)

Usage: python scripts/compute_scores.py --split dev [--workers 10] [--max-higher 5000]
       python scripts/compute_scores.py --split dev --max-higher 0 --overwrite   # leaderboard-comparable
       python scripts/compute_scores.py --split dev --max-higher 0 --temperature 25   # item 2 sweep
Non-default energy models refuse held-out assays unless --allow-held-out-sensitivity is given.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from foldfit.data import load_assay, load_lm_scores, registry
from foldfit.evo import PSSM
from foldfit.physics import pair_marginals, raw_scores, relative_scores

OUT = "data/processed/scores"


_WT_MARGINALS = None  # set per assay in the worker initializer


def set_energy_model(temperature: float, params: str) -> None:
    """Folding temperature (C) and parameter set, applied before any fold compound is created.
    Called in the parent and again in every worker, so the setting never depends on fork."""
    import RNA
    if params == "andronescu2007":
        RNA.params_load_RNA_Andronescu2007()
    RNA.cvar.temperature = temperature


def _init(wt_marginals, temperature=37.0, params="turner2004"):
    global _WT_MARGINALS
    _WT_MARGINALS = wt_marginals
    set_energy_model(temperature, params)


def _work(args):
    seq, ref = args
    return raw_scores(seq, ref, wt_marginals=_WT_MARGINALS)


def score_assay(assay: str, workers: int, max_higher: int, seed: int = 562,
                temperature: float = 37.0, params: str = "turner2004") -> pd.DataFrame:
    reg = registry()
    ref_db = reg.loc[assay, "ref_structure"]
    df, wt = load_assay(assay)
    if max_higher:  # 0 means "score every variant" (leaderboard-comparable)
        low, high = df[df.n_mut <= 2], df[df.n_mut > 2]
        if len(high) > max_higher:
            high = high.sample(max_higher, random_state=seed)
        df = pd.concat([low, high]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # WT pair marginals, computed once, for the reference-free overlap scores.
    import RNA
    set_energy_model(temperature, params)
    fc_wt = RNA.fold_compound(wt)
    _, e_wt = fc_wt.mfe()
    fc_wt.exp_params_rescale(e_wt)
    fc_wt.pf()
    wt_marginals = pair_marginals(fc_wt, len(wt))

    with Pool(workers, initializer=_init, initargs=(wt_marginals, temperature, params)) as pool:
        raws = list(tqdm(pool.imap(_work, [(s, ref_db) for s in df.sequence], chunksize=64),
                         total=len(df), desc=assay, leave=False))
    wt_raw = raw_scores(wt, ref_db, wt_marginals=wt_marginals)
    rel = pd.DataFrame([relative_scores(r, wt_raw) for r in raws])
    out = pd.concat([df[["mutant", "n_mut", "y", "sequence"]], rel], axis=1)

    try:
        pssm = PSSM(assay, wt)
        v = df.muts.map(pssm.score).values
        # On the engineered constructs the library mutates exactly the region that no Rfam model
        # covers, so every substitution lands on an insert state and the score is identically 0.
        # Record that as missing rather than as a constant column, which would otherwise look
        # like a score and give a silently undefined Spearman.
        n_informative = int(np.unique(v).size)
        if n_informative < 2:
            print(f"  !! {assay}: PSSM constant ({n_informative} distinct value); no mutated "
                  f"position maps to an HMM match state -> recorded as missing", flush=True)
            out["pssm"] = np.nan
        else:
            out["pssm"] = v
    except Exception as e:                       # noqa: BLE001 - see below
        # The PSSM is a secondary baseline and most engineered-ribozyme assays have no Rfam MSA
        # at all. Folding this assay cost hours, so a baseline that cannot be built is recorded
        # as missing and printed, never raised: a raise here threw away a whole run once
        # (AssertionError "WT not found in a2m for Kobori_2018_ribozyme", 2026-11-29).
        print(f"  !! {assay}: no PSSM ({type(e).__name__}: {e})", flush=True)
        out["pssm"] = np.nan
    lm = load_lm_scores(assay)
    if lm is not None:
        out = out.merge(lm, on="mutant", how="left")
    out["assay_id"] = assay
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "held-out"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-higher", type=int, default=5000)
    ap.add_argument("--assays", nargs="*")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute assays that already have a score file")
    ap.add_argument("--temperature", type=float, default=37.0,
                    help="folding temperature in C (planned cluster work item 2)")
    ap.add_argument("--params", default="turner2004", choices=["turner2004", "andronescu2007"])
    ap.add_argument("--allow-held-out-sensitivity", action="store_true",
                    help="permit a non-default energy model on held-out assays (post-hoc "
                         "robustness only; log it in results/log.md first)")
    a = ap.parse_args()
    default_model = a.temperature == 37.0 and a.params == "turner2004"
    # A non-default energy model never writes into the main score directory.
    out_dir = OUT if default_model else (
        f"{OUT}_T{a.temperature:g}" + ("" if a.params == "turner2004" else f"_{a.params}"))
    os.makedirs(out_dir, exist_ok=True)
    reg = registry()
    assays = a.assays or reg.index[reg.split == a.split].tolist()
    held = [x for x in assays if reg.loc[x, "split"] == "held-out"]
    if held and not default_model and not a.allow_held_out_sensitivity:
        raise SystemExit(f"refusing a non-default energy model on held-out assays {held} "
                         "without --allow-held-out-sensitivity (results/log.md, 2026-11-30 item 2)")
    print(f"energy model: {a.params} at {a.temperature:g} C -> {out_dir}/", flush=True)
    for assay in sorted(assays, key=lambda x: reg.loc[x, "length"]):
        assert reg.loc[assay, "split"] == a.split or a.assays, assay
        path = f"{out_dir}/{assay}.parquet"
        if os.path.exists(path) and not a.overwrite:
            continue
        out = score_assay(assay, a.workers, a.max_higher, temperature=a.temperature, params=a.params)
        if not default_model:
            out["temperature_C"] = a.temperature
            out["energy_params"] = a.params
        out.to_parquet(path, index=False)
        print(f"{assay}: {len(out)} variants, incompatible={out.incompatible.sum()}, "
              f"LM coverage={out.filter(like='lm_').notna().mean().round(3).to_dict()}", flush=True)


if __name__ == "__main__":
    main()
