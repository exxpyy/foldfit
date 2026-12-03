#!/usr/bin/env python3
"""Approach 1 in honest form: a product of Gaussian experts whose composition is chosen
out-of-fold, scored on all 31 RNAGym assays (PREREG Amendment 6).

Why this exists. `poe_equal` (Amendment 4) reaches a 31-assay macro of 0.265, but its three
components were chosen on the 21 development assays, which are inside those 31. That number is
therefore exploratory. Here NOTHING that predicts an assay has seen that assay's family:

  expert pool        bhatt (our folding ensemble score), cm (Rfam covariance model) and all six
                     RNAGym language models, including the two that were poor on development.
                     255 non-empty subsets; no hand-picking.
  weighting          equal  -- the plain product of experts, no parameters at all
                     fa     -- per-assay one-factor analysis by EM: x_k = a_k f + e_k,
                               e_k ~ N(0, psi_k), f ~ N(0,1), so E[f|x] = sum_k (a_k/psi_k) x_k
                               up to a positive scale. Uses the expert scores of that assay only,
                               never its fitness labels.
                     hier   -- Bayesian linear regression with RNA-type deviations, which DOES use
                               training-fold labels (scripts/combine_experts.py fit_hier)
  selection          nested leave-one-family-group-out over the 15 family groups. To predict the
                     assays of group g, the (subset, scheme) maximising the macro over the other
                     14 groups is used. With the tRNA group held out there is no tRNA training
                     assay, so its type mean drops out of the inner objective and the hierarchical
                     weights fall back to the global ones -- the honest consequence of RNAGym
                     having one tRNA family.

Every score is a log-likelihood ratio or a posterior expectation; every fit is EM or MAP, as
PROJECT.md requires. Evo 2 and the other language models enter only as precomputed likelihood
ratios and are never trained.

Usage:
  python scripts/leaderboard.py --workers 30                  # all 31 assays, nested LOGO
  python scripts/leaderboard.py --workers 30 --split dev       # development only (sanity)
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_s = importlib.util.spec_from_file_location("ce", ROOT / "scripts/combine_experts.py")
ce = importlib.util.module_from_spec(_s)
_s.loader.exec_module(ce)

POOL = ["bhatt", "cm", "lm_evo2", "lm_RNAErnie", "lm_NT", "lm_evo1.5", "lm_evo1", "lm_GenSLM"]
SCHEMES = ["equal", "fa"]
TYPES = ce.TYPES
SEED, B = 562, 5000
_A = None


# ---------------------------------------------------------------- one-factor analysis from a covariance
def fa_from_cov(C: np.ndarray, iters: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """EM for x = a f + e, f ~ N(0,1), e ~ N(0, diag(psi)), a_k >= 0; returns a_k / psi_k.

    The Gaussian likelihood depends on the data only through the sample covariance C, so EM can be
    run on C alone (k x k work instead of n x k). E step: E[f | x] = w' x with w = psi^-1 a / s and
    Var[f | x] = 1/s, where s = 1 + a' psi^-1 a. M step: the usual regression of x on E[f | x].

    **Loadings are constrained to a_k >= 0** (a projected M step, i.e. MAP under a prior with
    positive support rather than unconstrained ML). Every expert here is signed so that a higher
    score means a fitter variant, so a negative loading is not a meaningful alternative hypothesis:
    it is the sign ambiguity of the latent factor (f and -f give the same likelihood) resolving the
    wrong way when the factor is weak. Left unconstrained, EM can return a large negative weight on
    a nearly uncorrelated expert, which breaks the product of experts (the weights no longer sum to
    a positive number). With the constraint, an expert that carries nothing for this assay is
    driven to a_k = 0 and simply drops out of the product.
    """
    k = len(C)
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    C = C / np.outer(d, d)                      # work on the correlation matrix
    a = np.sqrt(np.clip(np.diag(C) - 0.5, 1e-3, None))
    psi = np.clip(np.diag(C) - a ** 2, 1e-6, None)
    for _ in range(iters):
        ip = a / psi
        s = 1.0 + ip @ a                        # a' psi^-1 a + 1
        w = ip / s                              # E[f | x] = w' x
        v = 1.0 / s                             # Var[f | x]
        Cw = C @ w
        a_new = np.clip(Cw / (v + w @ Cw), 0.0, None)   # M step, projected onto a_k >= 0
        psi_new = np.clip(np.diag(C) - a_new * Cw, 1e-6, None)
        if np.max(np.abs(a_new - a)) < tol:
            a, psi = a_new, psi_new
            break
        a, psi = a_new, psi_new
    return (a / psi) / d                        # undo the correlation scaling


def _load_assay(args):
    assay, rna_type, fam, split = args
    d = pd.read_parquet(ROOT / f"data/processed/scores/{assay}.parquet",
                        columns=["mutant", "n_mut", "y"] + [c for c in POOL if c != "cm"])
    cm = ROOT / f"data/processed/cm_scores/{assay}.parquet"
    d = d.merge(pd.read_parquet(cm), on="mutant", how="left") if cm.exists() else d.assign(cm=np.nan)
    d = d.replace([np.inf, -np.inf], np.nan)
    Z = np.column_stack([ce.rint(d[c].to_numpy(float)) for c in POOL])
    return dict(assay=assay, rna_type=rna_type, fam=fam, split=split, Z=Z,
                y=d.y.to_numpy(float), n_mut=d.n_mut.to_numpy(float))


def load(split: str, workers: int) -> list[dict]:
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    if split != "all":
        reg = reg[reg.split == split]
    jobs = [(r.assay_id, r.rna_type, r.family_group, r.split) for _, r in reg.iterrows()]
    with Pool(min(workers, len(jobs))) as p:
        out = p.map(_load_assay, jobs)
    return out


# ---------------------------------------------------------------- per-assay score of every candidate
def _candidates(a: dict) -> dict:
    """Spearman (raw and count-controlled) of every (subset, scheme) for one assay."""
    Z, y = a["Z"], a["y"]
    avail = np.isfinite(Z).mean(0) > 0.5
    ok = np.isfinite(y)
    rows = {}
    # correlation matrix over complete rows of the available experts, for the FA weights
    cols = np.where(avail)[0]
    full = np.isfinite(Z[:, cols]).all(1) & ok
    C_all = np.cov(Z[np.ix_(full, cols)], rowvar=False) if full.sum() > 10 else None
    for r in range(1, len(POOL) + 1):
        for sub in itertools.combinations(range(len(POOL)), r):
            use = [i for i in sub if avail[i]]
            if not use:
                continue
            for scheme in SCHEMES:
                if scheme == "equal":
                    w = np.ones(len(use))
                else:
                    if C_all is None:
                        continue
                    idx = [list(cols).index(i) for i in use]
                    w = fa_from_cov(C_all[np.ix_(idx, idx)]) if len(use) > 1 else np.ones(1)
                    if not np.isfinite(w).all() or (w <= 0).all():
                        continue
                p = ce.poe(Z[:, use], np.asarray(w, float))
                rows[(sub, scheme)] = (ce.spearman(p, y), ce.partial(p, y, -a["n_mut"]))
    return rows


def _work(i):
    a = _A[i]
    return a["assay"], _candidates(a)


def _init(A):
    global _A
    _A = A


def macro_of(R: pd.DataFrame, col: str) -> float:
    tm = [R[R.rna_type == t][col].mean() for t in TYPES]
    tm = [v for v in tm if pd.notna(v)]
    return float(np.mean(tm)) if tm else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["all", "dev"])
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    A = load(a.split, a.workers)
    meta = pd.DataFrame([{k: x[k] for k in ("assay", "rna_type", "fam", "split")} for x in A])
    print(f"{len(A)} assays, {meta.fam.nunique()} family groups, "
          f"{sum(len(x['y']) for x in A):,} variants; pool {POOL}", flush=True)

    with Pool(min(a.workers, len(A)), initializer=_init, initargs=(A,)) as p:
        tab = dict(p.map(_work, range(len(A))))
    keys = sorted(set().union(*[set(v) for v in tab.values()]), key=lambda k: (len(k[0]), k))
    print(f"{len(keys)} candidate models scored on every assay", flush=True)

    # long table: assay x candidate
    rows = []
    for assay, d in tab.items():
        m = meta[meta.assay == assay].iloc[0]
        for k, (rho, rho_p) in d.items():
            rows.append(dict(assay=assay, rna_type=m.rna_type, fam=m.fam, split=m.split,
                             subset=",".join(POOL[i] for i in k[0]), scheme=k[1],
                             rho=rho, rho_p=rho_p))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / f"results/leaderboard_candidates_{a.split}.csv", index=False)

    # A candidate is only admissible if it scores EVERY assay. Otherwise the inner objective would
    # compare models on different assay sets and reward sparse coverage: `cm` alone has no score on
    # the 13 in-vitro-selected assays with no Rfam family, and its macro over the 18 it does cover
    # beats every complete model. A subset keeps full coverage as long as it contains one expert
    # that is always available, since a missing expert drops out of the product variant by variant.
    n_assays = T.assay.nunique()
    T_all = T                      # kept so the single-expert comparators can still be reported
    cov = T[T.rho.notna()].groupby(["subset", "scheme"]).assay.nunique()
    full = set(cov[cov == n_assays].index)
    dropped = T.groupby(["subset", "scheme"]).ngroups - len(full)
    T = T[[k in full for k in zip(T.subset, T.scheme)]]
    print(f"{len(full)} candidates score all {n_assays} assays; {dropped} dropped for partial coverage")

    # ---------------- nested leave-one-family-group-out selection
    groups = sorted(meta.fam.unique())
    picks, oof = [], []
    for g in groups:
        tr = T[T.fam != g]
        sc = tr.groupby(["subset", "scheme"]).apply(
            lambda d: macro_of(d, "rho"), include_groups=False).dropna()
        best = sc.idxmax()
        te = T[(T.fam == g) & (T.subset == best[0]) & (T.scheme == best[1])]
        picks.append(dict(fam=g, subset=best[0], scheme=best[1], inner_macro=float(sc.max()),
                          n_assays=te.assay.nunique()))
        oof.append(te)
    P = pd.DataFrame(picks)
    O = pd.concat(oof, ignore_index=True)
    O.to_csv(ROOT / f"results/leaderboard_oof_{a.split}.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== nested selection: what each held-out family group was predicted with ===")
    print(P.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    print("\n=== OUT-OF-FOLD per assay ===")
    print(O[["assay", "rna_type", "subset", "scheme", "rho", "rho_p"]].sort_values("assay")
          .to_string(index=False, float_format=lambda v: f"{v: .3f}"))

    ref = {}
    for name, sub, sch in [("poe_equal (Amendment 4 trio)", "bhatt,cm,lm_RNAErnie", "equal"),
                           ("poe_fa (Amendment 4 trio)", "bhatt,cm,lm_RNAErnie", "fa"),
                           ("bhatt alone", "bhatt", "equal"),
                           ("cm alone", "cm", "equal"),
                           ("Evo 2 (7B) alone", "lm_evo2", "equal"),
                           ("RNA-ERNIE alone", "lm_RNAErnie", "equal")]:
        d = T_all[(T_all.subset == sub) & (T_all.scheme == sch)]
        if len(d):
            ref[name] = d
    print("\n=== macro over type means (mean of Ribozyme, tRNA, Aptamer means) ===")
    summ = []
    for name, d in [("PoE, nested out-of-fold selection", O)] + list(ref.items()):
        summ.append(dict(model=name, **{t: d[d.rna_type == t].rho.mean() for t in TYPES},
                         macro=macro_of(d, "rho"), macro_count_controlled=macro_of(d, "rho_p"),
                         n_assays=d.assay.nunique()))
    S = pd.DataFrame(summ)
    print(S.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    if a.split == "all":
        lb = pd.read_csv(ROOT / "data/raw/leaderboard_signed_3ncRNA.csv")
        ours = S[S.n_assays == 31][["model", "Ribozyme", "tRNA", "Aptamer", "macro"]].copy()
        ours["model"] = "FOLD-FIT " + ours.model
        ours = ours.rename(columns={"macro": "macro_3ncRNA"})
        tbl = pd.concat([ours, lb]).sort_values("macro_3ncRNA", ascending=False)
        print("\n=== all 31 assays beside the published RNAGym leaderboard (v0.1.1) ===")
        print(tbl.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

        # family-group cluster bootstrap of the out-of-fold macro against each published model
        rng = np.random.default_rng(SEED)
        oofm = O.set_index("assay")
        print(f"\n=== out-of-fold macro minus each comparator: family-group cluster bootstrap "
              f"({B} resamples, seed {SEED}) ===")
        for name, d in ref.items():
            dd = d.set_index("assay")
            common = oofm.index.intersection(dd.index)
            if len(common) < 31:
                print(f"  {name:30s} skipped ({len(common)} shared assays)")
                continue
            diff = pd.DataFrame(dict(rna_type=oofm.loc[common, "rna_type"],
                                     fam=oofm.loc[common, "fam"],
                                     d=oofm.loc[common, "rho"] - dd.loc[common, "rho"]))
            obs = macro_of(oofm.loc[common], "rho") - macro_of(dd.loc[common], "rho")
            ug = diff.fam.unique()
            bs = []
            for _ in range(B):
                pick = rng.choice(ug, len(ug))
                r = pd.concat([diff[diff.fam == g] for g in pick])
                tm = [r[r.rna_type == t].d.mean() for t in TYPES]
                bs.append(np.mean([v for v in tm if pd.notna(v)]))
            lo, hi = np.quantile(bs, [0.025, 0.975])
            w = stats.wilcoxon(diff.d).pvalue
            print(f"  {name:30s} {obs:+.4f}  [{lo:+.4f}, {hi:+.4f}]  wins "
                  f"{int((diff.d > 0).sum())}/{len(diff)}  Wilcoxon p {w:.4f}"
                  f"  {'excludes 0' if lo > 0 or hi < 0 else ''}")

    (ROOT / f"results/leaderboard_picks_{a.split}.json").write_text(
        json.dumps(dict(pool=POOL, schemes=SCHEMES, picks=picks,
                        summary=S.to_dict("records")), indent=1))
    print(f"\n-> results/leaderboard_oof_{a.split}.csv, leaderboard_picks_{a.split}.json")


if __name__ == "__main__":
    main()
