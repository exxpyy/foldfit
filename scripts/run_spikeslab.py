#!/usr/bin/env python3
"""Spike-and-slab mechanism model on development assays.

Fits four nested models per assay and compares them by held-out log predictive density. The
nesting is the point: the per-position additive model is `additive` (pi = 1), a member of the
same family, so "additive beats the mixture" is no longer a comparison with an outside method
but a statement about where on the sparsity axis the data sits.

Three nested comparisons fall out:

  full vs ensemble_only   are beyond-fold positions needed at all?
  full vs site_only       does the folding ensemble add anything beyond free per-position
                          effects?  site_only is exactly alpha = 0, so this is THE test of the
                          project's hypothesis
  full vs additive        does sparsity help, i.e. do only some positions need their own effect?

Two cross-validation schemes, because a peer reviewer correctly pointed out they ask different
questions:

  variant    5-fold over variants. Other substitutions at a held-out variant's position stay in
             training, so this measures prediction at a partly observed position.
  position   5-fold over positions. Every variant at a held-out position is in the test fold, so
             q_p and beta_p were never fit; the model must fall back on the prior (q = pi,
             beta = 0). This measures generalisation to an unseen position.

Writes results/spikeslab/<assay>.json and a tidy summary table.

Usage:
  python scripts/run_spikeslab.py --score bhatt --workers 6
  python scripts/run_spikeslab.py --score bhatt --assays Roberts_2023_hh_ribozyme
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from foldfit.data import parse_mutant, registry  # noqa: E402
from foldfit.evaluate import rint  # noqa: E402
from foldfit.models import spikeslab as ss  # noqa: E402

OUT = Path("results/spikeslab")
SEED = 562
MODES = ["full", "ensemble_only", "site_only", "additive"]


def prepare(assay: str, score: str):
    reg = registry()
    d = pd.read_parquet(f"data/processed/scores/{assay}.parquet")
    d = d[(d.n_mut <= 2) & np.isfinite(d.y)].reset_index(drop=True)
    muts = d.mutant.map(parse_mutant)
    pos = np.array([[m[0][1], m[1][1] if len(m) > 1 else -1] for m in muts])
    pos = np.sort(np.where(pos < 0, 10**9, pos), axis=1)
    pos = np.where(pos == 10**9, -1, pos)
    L = int(reg.loc[assay, "length"])

    s = d[score].to_numpy(float).copy()
    fin = np.isfinite(s)
    if fin.sum() == 0:
        raise ValueError(f"{assay}: score {score} is entirely missing")
    s[~fin] = s[fin].min() - 5 * s[fin].std()
    S = s / (s.std() + 1e-12)
    y = rint(d.y.to_numpy())
    return ss.Data(y=y, S=S, pos=pos, L=L), d


def folds_by_variant(n, k, rng):
    idx = rng.permutation(n)
    return [idx[i::k] for i in range(k)]


def folds_by_position(data: ss.Data, k, rng):
    obs = np.where(data.observed)[0]
    shuffled = rng.permutation(obs)
    groups = [set(shuffled[i::k].tolist()) for i in range(k)]
    out = []
    for g in groups:
        in_test = np.array([(p0 in g) or (p1 in g)
                            for p0, p1 in data.pos])
        out.append(np.where(in_test)[0])
    return out


def cv_lpd(data: ss.Data, mode: str, scheme: str, k=5, seed=SEED, unseen_rule="plugin"):
    """Mean held-out log predictive density per variant.

    unseen_rule (position CV only): "plugin" sets an unseen position's effect to its prior mean
    (beta = 0, the original implementation); "integrate" integrates it over its prior
    N(0, tau^2), which is the model's actual predictive density (ss.predict_integrated)."""
    rng = np.random.default_rng(seed)
    folds = (folds_by_variant(len(data.y), k, rng) if scheme == "variant"
             else folds_by_position(data, k, rng))
    lpds = []
    for te in folds:
        if len(te) == 0 or len(te) == len(data.y):
            continue
        tr_mask = np.ones(len(data.y), bool)
        tr_mask[te] = False
        f = ss.fit(data.subset(np.where(tr_mask)[0]), mode=mode,
                   n_restarts=3, max_iter=60, seed=seed)
        if scheme == "position":
            # positions never seen in training fall back on the prior
            seen = np.zeros(data.L, bool)
            for p0, p1 in data.pos[tr_mask]:
                seen[p0] = True
                if p1 >= 0:
                    seen[p1] = True
            f.q = np.where(seen, f.q, f.pi)
            f.beta = np.where(seen, f.beta, 0.0)
            if unseen_rule == "integrate":
                lpd = ss.predict_integrated(data.subset(te), f, ~seen)
                lpds.append(float(np.mean(lpd)))
                continue
        _, lpd = ss.predict(data.subset(te), f)
        lpds.append(float(np.mean(lpd)))
    return float(np.mean(lpds)) if lpds else np.nan


def run_one(args):
    assay, score, schemes, unseen_rule = args
    try:
        data, d = prepare(assay, score)
    except Exception as exc:
        return {"assay": assay, "error": str(exc)}

    res = {"assay": assay, "score": score, "n_variants": int(len(data.y)),
           "L": int(data.L), "n_positions_observed": int(data.observed.sum()),
           "n_single": int(data.single.sum())}

    fits = {}
    for mode in MODES:
        f = ss.fit(data, mode=mode, n_restarts=6, max_iter=120, seed=SEED)
        fits[mode] = f
        p = f.params
        res[f"{mode}_elbo"] = f.elbo_trace[-1]
        res[f"{mode}_alpha"] = p["alpha"]
        res[f"{mode}_pi"] = p["pi"]
        res[f"{mode}_sigma"] = p["sigma"]
        res[f"{mode}_eff_positions"] = p["eff_positions"]
        vd = ss.variance_decomposition(data, f)
        for k, v in vd.items():
            res[f"{mode}_{k}"] = v

    for scheme in schemes:
        for mode in MODES:
            res[f"lpd_{scheme}_{mode}"] = cv_lpd(data, mode, scheme, unseen_rule=unseen_rule)

    q = fits["full"].q
    res["q_posteriors"] = [round(float(v), 4) for v in q]
    res["beta"] = [round(float(v), 4) for v in fits["full"].beta]
    res["observed"] = [bool(v) for v in data.observed]

    out_dir = OUT if unseen_rule == "plugin" else Path(f"{OUT}_{unseen_rule}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{assay}.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="bhatt")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--assays", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--schemes", nargs="*", default=["variant", "position"])
    ap.add_argument("--unseen", default="plugin", choices=["plugin", "integrate"],
                    help="how position-level CV scores never-seen positions (see cv_lpd)")
    a = ap.parse_args()

    reg = registry()
    assays = a.assays or reg.index[reg.split == a.split].tolist()
    assays = [x for x in assays if Path(f"data/processed/scores/{x}.parquet").exists()]
    print(f"{len(assays)} assays, score = {a.score}, schemes = {a.schemes}\n")

    jobs = [(x, a.score, a.schemes, a.unseen) for x in assays]
    with Pool(a.workers) as pool:
        out = pool.map(run_one, jobs)

    rows = [r for r in out if "error" not in r]
    for r in out:
        if "error" in r:
            print(f"  !! {r['assay']}: {r['error']}")
    if not rows:
        return
    T = pd.DataFrame([{k: v for k, v in r.items()
                       if not isinstance(v, list)} for r in rows])
    # dev keeps its historical name; any other split gets its own file and never overwrites dev
    tag = ("" if a.split == "dev" else f"_{a.split}") + ("" if a.unseen == "plugin" else f"_{a.unseen}")
    summary = f"results/spikeslab_summary{tag}.csv"
    T.to_csv(summary, index=False)

    pd.set_option("display.width", 250)
    for scheme in a.schemes:
        cols = [f"lpd_{scheme}_{m}" for m in MODES if f"lpd_{scheme}_{m}" in T]
        if not cols:
            continue
        print(f"\n=== held-out log predictive density per variant, {scheme} CV ===")
        print(T[["assay"] + cols].to_string(index=False,
                                            float_format=lambda v: f"{v: .4f}"))
        print("\nmedian:")
        print(T[cols].median().to_string(float_format=lambda v: f"{v: .4f}"))
        full = T[f"lpd_{scheme}_full"]
        for m in ["ensemble_only", "site_only", "additive"]:
            c = f"lpd_{scheme}_{m}"
            if c in T:
                dif = (full - T[c]).dropna()
                print(f"  full - {m:14s}: median {dif.median(): .4f}  "
                      f"wins {int((dif > 0).sum())}/{len(dif)}")

    print("\n=== how much of the latent fitness acts through the folding ensemble ===")
    cols = ["assay", "additive_alpha", "additive_fold_share", "additive_var_fold",
            "additive_var_site", "full_pi", "L"]
    cols = [c for c in cols if c in T]
    print(T[cols].to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    if "additive_fold_share" in T:
        print(f"\nmedian fold share of explained latent variance: "
              f"{T['additive_fold_share'].median():.4f}")
    print(f"\n-> {summary}  and  {OUT if a.unseen == 'plugin' else str(OUT) + '_' + a.unseen}/<assay>.json")


if __name__ == "__main__":
    main()
