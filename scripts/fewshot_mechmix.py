#!/usr/bin/env python3
"""PREREG Amendment 13: the few-shot model class, and a labelled comparator.

Everything is computed inside this one script on a single set of 10%/90% splits, so every model is
scored on identical evaluation variants. Nothing is compared against a number produced elsewhere:
a split computed from a different row filtering would not be the same split.

Models, all fitted on the same 10% of each assay and scored on the same 90%:

  bhatt            the ensemble score alone. Cannot use labels at all -- the only thing fittable to
                   a single score is a monotone transform, and Spearman is invariant to it, so its
                   few-shot score EQUALS its zero-shot score by construction.
  evo2             likewise.
  evo2 + count     Amendment 13 AX.2, the comparator. Two features, so per-assay reweighting does
                   change the ranking. This gives the strongest published model the advantage our
                   method has.
  8 experts        the Amendment 7 procedure in its weakly regularized limit: ridge over the eight
                   expert columns, fitted per assay.
  mechmix-fs       Amendment 13 AX.1, the richer model class. In few-shot the latent indicator no
                   longer has to be amortized onto covariates: q_p is fitted FOR THE TARGET ASSAY,
                   which is the original Approach 4 idea, now usable at any mutation count.
  mechmix-fs + 8   both, as one design.

  python scripts/fewshot_mechmix.py --split dev
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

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
fs = _mod("fs", "scripts/fewshot.py")

POOL, TYPES = hl.POOL, ce.TYPES
RIDGE = 1e-2          # ridge on the linear coefficients, fixed, not tuned per assay
LAM_W = 0.3           # ridge on the per-assay position weights; the dev-selected value of 12 AW


def ridge_fit(X, y, lam=RIDGE):
    k = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(k), X.T @ y)


def mech_fit(p, ad, y_ad, lam_w=LAM_W):
    """Fit (w_a, b_a) for ONE assay on its adaptation set. q_p is now assay-specific."""
    F, n = p["F"], p["n"]
    sel = np.zeros(n, bool); sel[ad] = True
    keep = sel[p["vi"]]
    vi, pi_ = p["vi"][keep], p["pi"][keep]
    remap = -np.ones(n, int); remap[ad] = np.arange(len(ad))
    vi = remap[vi]

    def terms(w):
        q = expit(F @ w)
        m = np.bincount(vi, weights=q[pi_], minlength=len(ad))
        v = np.bincount(vi, weights=(q * (1 - q))[pi_], minlength=len(ad))
        return q, m, v

    def obj(w):
        _, m, v = terms(w)
        X = np.column_stack([np.ones(len(ad)), p["S"][ad], m])
        A = X.T @ X; A[2, 2] += v.sum()
        b = np.linalg.solve(A + 1e-8 * np.eye(3), X.T @ y_ad)
        r = y_ad - X @ b
        sse = float(r @ r) + b[2] ** 2 * float(v.sum())
        return 0.5 * len(ad) * np.log(max(sse, 1e-12)) + 0.5 * lam_w * float(w @ w)

    res = minimize(obj, np.zeros(F.shape[1]), method="L-BFGS-B", options=dict(maxiter=150))
    _, m, v = terms(res.x)
    X = np.column_stack([np.ones(len(ad)), p["S"][ad], m])
    A = X.T @ X; A[2, 2] += v.sum()
    b = np.linalg.solve(A + 1e-8 * np.eye(3), X.T @ y_ad)
    return res.x, b


def mech_score(p, w, b, idx):
    q = expit(p["F"] @ w)
    sel = np.zeros(p["n"], bool); sel[idx] = True
    keep = sel[p["vi"]]
    remap = -np.ones(p["n"], int); remap[idx] = np.arange(len(idx))
    m = np.bincount(remap[p["vi"][keep]], weights=q[p["pi"][keep]], minlength=len(idx))
    return b[1] * p["S"][idx] + b[2] * m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "all"])
    a = ap.parse_args()

    packs = mz.load(a.split)
    A = ce.load(a.split, POOL)
    rows = []
    print(f"{len(packs)} assays; one shared 10%/90% split per assay (seed {fs.SEED})\n", flush=True)

    for assay, p in packs.items():
        d = A[A.assay == assay].set_index("mutant")
        d = d.reindex(p["mutant"])                       # align to the mechmix row order
        X8 = np.nan_to_num(ce.X_of(d, POOL))
        evo = np.nan_to_num(d["lm_evo2_z"].to_numpy(float))
        nmut = -d["n_mut"].to_numpy(float)
        y = p["y"]                                       # already rint within assay
        ok = np.isfinite(y) & np.isfinite(X8).all(1)
        mask = fs.split_assay(assay, p["n"]) & ok
        ad = np.flatnonzero(mask)
        ev = np.flatnonzero((~mask) & ok)
        if len(ad) < 20 or len(ev) < 50:
            print(f"  skip {assay}: {len(ad)} adaptation / {len(ev)} evaluation")
            continue
        y_ad = ce.rint(y[ad])

        out = dict(assay=assay, rna_type=p["rna_type"], fam=p["fam"],
                   n_ad=len(ad), n_ev=len(ev))
        out["bhatt"] = ce.spearman(p["S"][ev], y[ev])
        out["evo2"] = ce.spearman(evo[ev], y[ev])
        Xc = np.column_stack([np.ones(len(ad)), evo[ad], nmut[ad]])
        bc = ridge_fit(Xc, y_ad)
        out["evo2_plus_count"] = ce.spearman(
            np.column_stack([np.ones(len(ev)), evo[ev], nmut[ev]]) @ bc, y[ev])
        b8 = ridge_fit(np.column_stack([np.ones(len(ad)), X8[ad]]), y_ad)
        out["experts8"] = ce.spearman(
            np.column_stack([np.ones(len(ev)), X8[ev]]) @ b8, y[ev])
        w, bm = mech_fit(p, ad, y_ad)
        out["mechmix_fs"] = ce.spearman(mech_score(p, w, bm, ev), y[ev])
        mcomb_ad = mech_score(p, w, bm, ad)
        mcomb_ev = mech_score(p, w, bm, ev)
        bb = ridge_fit(np.column_stack([np.ones(len(ad)), X8[ad], mcomb_ad]), y_ad)
        out["mechmix_fs_plus_8"] = ce.spearman(
            np.column_stack([np.ones(len(ev)), X8[ev], mcomb_ev]) @ bb, y[ev])
        rows.append(out)
        print(f"  {assay:32s} ad {len(ad):5d} ev {len(ev):6d}  "
              f"8exp {out['experts8']:+.3f}  mech {out['mechmix_fs']:+.3f}  "
              f"evo2+cnt {out['evo2_plus_count']:+.3f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(ROOT / f"results/fewshot_mechmix_{a.split}.csv", index=False)
    MODELS = ["bhatt", "evo2", "evo2_plus_count", "experts8", "mechmix_fs", "mechmix_fs_plus_8"]
    LAB = {"bhatt": "bhatt alone (labels unusable)",
           "evo2": "Evo 2 alone (labels unusable)",
           "evo2_plus_count": "Evo 2 + mutation count, per assay  <- comparator",
           "experts8": "8 experts, per assay (Amendment 7 limit)",
           "mechmix_fs": "MechMix-ZS fitted per assay",
           "mechmix_fs_plus_8": "MechMix-ZS + 8 experts"}
    print(f"\n=== all models, same 10% adaptation / same 90% evaluation ({len(R)} assays) ===")
    for m in MODELS:
        print(f"  {LAB[m]:44s} macro {lb.macro_of(R, m):+.4f}   " +
              "  ".join(f"{t} {R[R.rna_type == t][m].mean():+.4f}"
                        for t in TYPES if (R.rna_type == t).any()))
    base = lb.macro_of(R, "experts8")
    print(f"\n=== PREREG Amendment 13 AZ ===")
    for m in ["mechmix_fs", "mechmix_fs_plus_8"]:
        v = lb.macro_of(R, m)
        d = R[m] - R["experts8"]
        print(f"  {LAB[m]:38s} {v:+.4f} vs 8-expert {base:+.4f}  ({v - base:+.4f})  "
              f"wins {int((d > 0).sum())}/{len(R)}  -> "
              f"{'ACCEPTED' if v > base else 'DECLINED'}")
    c = lb.macro_of(R, "evo2_plus_count")
    print(f"\n  comparator: Evo 2 + count {c:+.4f} vs our 8-expert {base:+.4f} "
          f"({base - c:+.4f} in our favour)")
    print(f"-> results/fewshot_mechmix_{a.split}.csv")


if __name__ == "__main__":
    main()
