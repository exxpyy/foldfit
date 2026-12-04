#!/usr/bin/env python3
"""MechMix-ZS: the latent-mechanism model made zero-shot (PREREG Amendment 12).

Approach 4 already models "which positions matter beyond the folding ensemble" as latent Bernoulli
indicators fitted by variational EM, but it needs the target assay's own labels and is restricted to
<= 2 substitutions. Amendment 12 removes both blockers:

  1. The indicator is amortized onto label-free position covariates, so an unseen family is scored
     with no labels:      logit q_p = w' f_p        (a logistic model, not a network)
  2. Spearman is invariant to monotone transformations, so the sigmoid readout h() cannot affect the
     metric and is dropped for ranking. What is left is linear in the indicators, and the mean-field
     expectation is then EXACT for any mutation count, with no enumeration over configurations:

         y_ai = b0 + b1 S_ai + b2 sum_{p in M_ai} z_p + noise,   z_p ~ Bernoulli(q_p)
         E_q[(y - b0 - b1 S - b2 sum z)^2]
             = (y - b0 - b1 S - b2 sum_p q_p)^2 + b2^2 sum_p q_p (1 - q_p)

     The second term is the variance of a sum of independent Bernoullis; keeping it is what makes
     the bound exact rather than a point approximation.

Ranking score:  b1 * S_ai + b2 * sum_{p in M_ai} q_p.

Switch-offs required by Amendment 12 AV, both reported:
  b2 = 0   -> the pure ensemble score (bhatt).
  w  = 0   -> q_p constant, so the mechanism term becomes b2 * pi * (number of substitutions):
              an ensemble-plus-mutation-count baseline. If MechMix-ZS cannot beat this, its position
              features carry nothing and it is counting mutations with extra steps.

  python scripts/mechmix_zs.py --split dev
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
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

TYPES = ce.TYPES
LAM_W = [0.03, 0.3, 3.0]          # ridge on w, chosen in the inner loop (Amendment 12 AW)
MUT = re.compile(r"^([ACGU])(\d+)([ACGU])$")
SEED = 562


# --------------------------------------------------------------------- features
def position_features(wt: str, db: str) -> np.ndarray:
    """Label-free covariates per position. Nothing here touches fitness."""
    L = len(wt)
    paired = np.array([c != "." for c in db], float)
    # distance to the nearest position of the opposite pairing state, normalized
    d = np.zeros(L)
    for p in range(L):
        same = paired[p]
        k = 1
        while p - k >= 0 or p + k < L:
            if (p - k >= 0 and paired[p - k] != same) or (p + k < L and paired[p + k] != same):
                break
            k += 1
        d[p] = min(k, L) / L
    pos = np.arange(L) / max(L - 1, 1)
    seq = np.array(list(wt))
    F = np.column_stack([
        np.ones(L), paired,
        (seq == "A").astype(float), (seq == "C").astype(float), (seq == "G").astype(float),
        d, pos,
    ])
    return F


def load(split: str):
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    ref = pd.read_parquet(ROOT / "data/raw/rnagym/fitness_prediction/reference_sheet_final.parquet"
                          ).set_index("dms_id")
    reg = reg[reg.split == split] if split != "all" else reg
    packs = {}
    for r in reg.itertuples():
        a = r.assay_id
        wt = ref.loc[a, "raw_construct_seq"].upper().replace("T", "U")
        db = str(r.ref_structure)
        if len(db) != len(wt):
            print(f"  skip {a}: reference {len(db)} nt vs construct {len(wt)} nt")
            continue
        d = pd.read_parquet(ROOT / f"data/processed/scores/{a}.parquet",
                            columns=["mutant", "n_mut", "y", "bhatt"])
        cmf = ROOT / f"data/processed/cm_scores/{a}.parquet"
        d = (d.merge(pd.read_parquet(cmf), on="mutant", how="left") if cmf.exists()
             else d.assign(cm=np.nan))
        d = d.replace([np.inf, -np.inf], np.nan)
        d = d[np.isfinite(d.y) & np.isfinite(d.bhatt)].reset_index(drop=True)
        vi, pi_ = [], []
        bad = 0
        for i, s in enumerate(d.mutant.astype(str).to_numpy()):
            for tok in s.split(","):
                m = MUT.match(tok.strip())
                if not m:
                    bad += 1
                    continue
                p = int(m.group(2)) - 1                     # the tables are 1-based
                if 0 <= p < len(wt) and wt[p] == m.group(1):
                    vi.append(i); pi_.append(p)
                else:
                    bad += 1
        if bad > 0.02 * max(len(d), 1):
            print(f"  skip {a}: {bad} mutation tokens did not match the wild type")
            continue
        # Per-position conservation (Amendment 12 AU), derived from the covariance-model score and
        # therefore label-free: how much the CM penalizes mutating position p, averaged over the
        # variants that touch it. Per-assay alignments are not stored, so this is the available
        # form of "conservation where an alignment exists"; 0 and flagged where no CM exists.
        cons = np.zeros(len(wt)); has_cm = 0.0
        if d.cm.notna().mean() > 0.5:
            has_cm = 1.0
            cmv = -d.cm.to_numpy(float)
            cnt = np.bincount(np.asarray(pi_, int), minlength=len(wt))
            tot = np.bincount(np.asarray(pi_, int), weights=cmv[np.asarray(vi, int)],
                              minlength=len(wt))
            with np.errstate(invalid="ignore", divide="ignore"):
                cons = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
            m = np.nanmean(cons) if np.isfinite(cons).any() else 0.0
            sd = np.nanstd(cons) if np.isfinite(cons).any() else 1.0
            cons = np.nan_to_num((cons - m) / (sd if sd > 1e-9 else 1.0))
        packs[a] = dict(
            mutant=d.mutant.astype(str).to_numpy(),
            y=ce.rint(d.y.to_numpy(float)), S=d.bhatt.to_numpy(float),
            k=d.n_mut.to_numpy(float), n=len(d), L=len(wt),
            vi=np.asarray(vi, int), pi=np.asarray(pi_, int),
            F=np.column_stack([position_features(wt, db), cons, np.full(len(wt), has_cm)]),
            rna_type=r.rna_type, fam=str(r.family_group))
    return packs


# --------------------------------------------------------------------- the model
def mech_terms(p, w):
    """m_i = sum_{p in M_i} q_p   and   v_i = sum_{p in M_i} q_p (1 - q_p), exactly."""
    q = expit(p["F"] @ w)
    m = np.bincount(p["vi"], weights=q[p["pi"]], minlength=p["n"])
    v = np.bincount(p["vi"], weights=(q * (1 - q))[p["pi"]], minlength=p["n"])
    return q, m, v


def solve_beta(packs, assays, w):
    """b = argmin sum_a (1/n_a) [ ||y - X b||^2 + b2^2 sum_i v_i ].  Closed form."""
    XtX = np.zeros((3, 3)); Xty = np.zeros(3); V = 0.0
    for a in assays:
        p = packs[a]
        _, m, v = mech_terms(p, w)
        X = np.column_stack([np.ones(p["n"]), p["S"], m])
        iw = 1.0 / max(p["n"], 1)
        XtX += iw * (X.T @ X); Xty += iw * (X.T @ p["y"]); V += iw * v.sum()
    A = XtX.copy(); A[2, 2] += V
    return np.linalg.solve(A + 1e-9 * np.eye(3), Xty), V


def elbo_obj(w, packs, assays, lam_w):
    """Negative profiled ELBO: 0.5 A log(SSE) + KL(q || Bern(pi)) + ridge on w."""
    b, _ = solve_beta(packs, assays, w)
    sse, kl, npos = 0.0, 0.0, 0
    qs = []
    for a in assays:
        p = packs[a]
        q, m, v = mech_terms(p, w)
        r = p["y"] - (b[0] + b[1] * p["S"] + b[2] * m)
        iw = 1.0 / max(p["n"], 1)
        sse += iw * (float(r @ r) + b[2] ** 2 * float(v.sum()))
        qs.append(q); npos += len(q)
    qa = np.clip(np.concatenate(qs), 1e-6, 1 - 1e-6)
    pi = float(qa.mean())
    kl = float((qa * np.log(qa / pi) + (1 - qa) * np.log((1 - qa) / (1 - pi))).sum()) / max(npos, 1)
    # The ridge covers the INTERCEPT as well as the slopes. With pi free at its optimum mean(q) the
    # KL term is minimized by a constant q, so it pushes toward saturation rather than away from it;
    # once q saturates the sigmoid gradient vanishes and the position features can never move off
    # zero. Penalizing w[0] keeps q in the responsive range so the features are actually estimable.
    # Logged as an implementation choice: Amendment 12 AU did not say whether the intercept is
    # penalized, and leaving it free makes the model collapse into its own w = 0 switch-off.
    return 0.5 * len(assays) * np.log(max(sse, 1e-12)) + kl + 0.5 * lam_w * float(w @ w)


def fit(packs, assays, lam_w, const_only=False):
    """const_only implements the w = 0 switch-off: q_p is one constant for every position."""
    d = packs[assays[0]]["F"].shape[1]
    w0 = np.zeros(d)
    if const_only:
        b, _ = solve_beta(packs, assays, w0)
        return w0, b
    res = minimize(elbo_obj, w0, args=(packs, assays, lam_w), method="L-BFGS-B",
                   options=dict(maxiter=200))
    b, _ = solve_beta(packs, assays, res.x)
    return res.x, b


def score(p, w, b):
    _, m, _ = mech_terms(p, w)
    return b[1] * p["S"] + b[2] * m


# --------------------------------------------------------------------- evaluation
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "all"])
    a = ap.parse_args()
    packs = load(a.split)
    groups = sorted({p["fam"] for p in packs.values()})
    print(f"{len(packs)} assays, {len(groups)} family groups, "
          f"{sum(p['n'] for p in packs.values()):,} variants", flush=True)
    print("baseline to beat as a 9th expert (PREREG AW): development macro 0.2853\n", flush=True)

    rows, picks = [], []
    for g in groups:
        tr = [x for x in packs if packs[x]["fam"] != g]
        te = [x for x in packs if packs[x]["fam"] == g]
        best = None
        for lam_w in LAM_W:                       # inner leave-one-family-group-out
            inner = []
            for h in sorted({packs[x]["fam"] for x in tr}):
                itr = [x for x in tr if packs[x]["fam"] != h]
                w, b = fit(packs, itr, lam_w)
                for x in [x for x in tr if packs[x]["fam"] == h]:
                    inner.append(dict(rna_type=packs[x]["rna_type"],
                                      rho=ce.spearman(score(packs[x], w, b), packs[x]["y"])))
            m = lb.macro_of(pd.DataFrame(inner), "rho")
            if best is None or m > best[1]:
                best = (lam_w, m)
        lam_w = best[0]
        w, b = fit(packs, tr, lam_w)
        w0, b0 = fit(packs, tr, lam_w, const_only=True)     # the mutation-count switch-off
        picks.append(dict(fam=g, lam_w=lam_w, inner=float(best[1]),
                          b1=float(b[1]), b2=float(b[2]), w=w.tolist()))
        print(f"  {g:34s} lam_w {lam_w:<5} b1 {b[1]:+.3f} b2 {b[2]:+.3f}", flush=True)
        for x in te:
            p = packs[x]
            rows.append(dict(assay=x, rna_type=p["rna_type"], fam=g,
                             mechmix_zs=ce.spearman(score(p, w, b), p["y"]),
                             switchoff_count=ce.spearman(score(p, w0, b0), p["y"]),
                             switchoff_ensemble=ce.spearman(p["S"], p["y"])))
    O = pd.DataFrame(rows)
    O.to_csv(ROOT / f"results/mechmix_zs_{a.split}.csv", index=False)
    (ROOT / f"results/mechmix_zs_picks_{a.split}.json").write_text(
        json.dumps(picks, indent=1, default=float))

    pd.set_option("display.width", 220)
    print("\n=== out-of-fold per assay ===")
    print(O.sort_values("mechmix_zs").to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print("\n=== standalone, against the switch-offs Amendment 12 AV requires ===")
    for col, lab in [("mechmix_zs", "MechMix-ZS (full)        "),
                     ("switchoff_count", "  w = 0: ensemble + count"),
                     ("switchoff_ensemble", "  b2 = 0: ensemble alone  ")]:
        print(f"  {lab}  macro {lb.macro_of(O, col):+.4f}   " +
              "  ".join(f"{t} {O[O.rna_type == t][col].mean():+.4f}"
                        for t in TYPES if (O.rna_type == t).any()))
    d1 = O.mechmix_zs - O.switchoff_count
    d2 = O.mechmix_zs - O.switchoff_ensemble
    print(f"\n  vs the count switch-off: mean {d1.mean():+.4f}, wins {int((d1 > 0).sum())}/{len(O)}")
    print(f"  vs ensemble alone:       mean {d2.mean():+.4f}, wins {int((d2 > 0).sum())}/{len(O)}")
    print(f"\n-> results/mechmix_zs_{a.split}.csv")


if __name__ == "__main__":
    main()
