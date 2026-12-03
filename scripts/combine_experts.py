#!/usr/bin/env python3
"""Probabilistic combination of the three evidence sources, for the RNAGym leaderboard.

DEVELOPMENT ASSAYS ONLY until frozen (PREREG Amendment 4). One representative per evidence
source, each fixed before any held-out number existed:

    fold        bhatt         ensemble Bhattacharyya (Amendment 1 B, the primary score)
    evolution   cm            Rfam covariance-model log-odds (Amendment 1 C); 18 of 31 assays
    language    lm_RNAErnie   best development language model (Amendment 1 E-bis)

The language-model and covariance-model scores are precomputed log-likelihood ratios from
published models; nothing here trains them.

Generative view shared by all three combiners. Within an assay, put every expert score and the
fitness on a common scale with the rank-based inverse-normal transform (rint). Treat each
expert's transformed score as a noisy linear measurement of a latent fitness f:

    x_k = a_k f + e_k,   e_k ~ N(0, psi_k),   f ~ N(0, 1)

so the posterior mean of f given the available experts is E[f | x] ∝ sum_k (a_k / psi_k) x_k:
a product of Gaussian experts. A missing expert (no Rfam family, or no score for a variant)
simply drops out of the product. The combiners differ only in where the weights a_k / psi_k
come from:

  poe_equal   equal weights: no parameters at all, the zero-shot product of experts
  poe_fa      a_k, psi_k estimated per assay by EM for one-factor analysis on the expert scores
              alone (unsupervised; no fitness labels of any assay)
  poe_hier    weights learned from labelled development assays by Bayesian linear regression,
              y_i ~ N(x_i' w_t, sigma^2), w_t = w_0 + u_t, u_t ~ N(0, lam^2 I), w_0 ~ N(0, I),
              with t the RNA type; MAP in closed form; lam chosen by an inner
              leave-one-family-group-out; reported leave-one-family-group-out

Metric: the leaderboard's (signed Spearman per assay, mean within RNA type, mean of type means),
and the co-primary count-controlled version (Amendment 1 D).

Usage:
  python scripts/combine_experts.py                       # dev, all combiners, nested LOGO
  python scripts/combine_experts.py --freeze configs/combine_experts.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["Ribozyme", "tRNA", "Aptamer"]
EXPERTS = ["bhatt", "cm", "lm_RNAErnie"]
LAMS = [0.03, 0.1, 0.3, 1.0]


def rint(x) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    m = np.isfinite(x)
    if m.sum() >= 2:
        out[m] = stats.norm.ppf((stats.rankdata(x[m]) - 0.5) / m.sum())
    return out


def load(split: str, experts=EXPERTS) -> pd.DataFrame:
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    if split != "all":
        reg = reg[reg.split == split]
    frames = []
    for _, r in reg.iterrows():
        d = pd.read_parquet(ROOT / f"data/processed/scores/{r.assay_id}.parquet")
        # every variant is scored (--max-higher 0); Pitt and Soo hold a few fewer rows than the
        # registry count because variants without a measured y were dropped when scoring
        assert len(d) >= 0.85 * r.n_variants, (r.assay_id, len(d), r.n_variants)
        cm = ROOT / f"data/processed/cm_scores/{r.assay_id}.parquet"
        d = d.merge(pd.read_parquet(cm), on="mutant", how="left") if cm.exists() else d.assign(cm=np.nan)
        d = d.replace([np.inf, -np.inf], np.nan)
        keep = ["mutant", "n_mut", "y"] + [e for e in experts if e in d.columns]
        d = d[keep].assign(assay=r.assay_id, rna_type=r.rna_type, fam=r.family_group, split=r.split)
        for e in experts:
            d[e + "_z"] = rint(d[e]) if e in d.columns else np.nan
        d["y_z"] = rint(d.y)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def X_of(df: pd.DataFrame, experts=EXPERTS) -> np.ndarray:
    return df[[e + "_z" for e in experts]].to_numpy()


# ------------------------------------------------------------------ combiners
def poe(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Posterior mean of f up to a positive scale: sum over AVAILABLE experts of w_k x_k / sum w_k."""
    avail = np.isfinite(X)
    W = np.where(avail, w[None, :], 0.0)
    num = (np.where(avail, X, 0.0) * W).sum(1)
    den = W.sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def fa_weights(X: np.ndarray, iters: int = 500) -> np.ndarray:
    """One-factor analysis by EM on complete rows; returns a_k / psi_k (BE562: EM, latent Gaussian)."""
    cols = np.isfinite(X).mean(0) > 0.5
    Xc = X[:, cols]
    Xc = Xc[np.isfinite(Xc).all(1)]
    k = Xc.shape[1]
    w = np.zeros(X.shape[1])
    if k == 1:
        w[cols] = 1.0
        return w
    C = np.cov(Xc.T)
    a, psi = np.full(k, 0.5), np.full(k, 0.5)
    for _ in range(iters):  # EM for x = a f + e, f ~ N(0,1), e ~ N(0, diag psi)
        Sig = np.outer(a, a) + np.diag(psi)
        beta = a @ np.linalg.inv(Sig)                # E[f | x] = beta x
        Ef2 = 1 - beta @ a + beta @ C @ beta         # average E[f^2 | x]
        a = (C @ beta) / Ef2
        psi = np.maximum(np.diag(C) - a * (C @ beta), 1e-3)
    if a.sum() < 0:                                  # orient so that experts point the same way
        a = -a
    w[cols] = a / psi
    return w


def fit_hier(tr: pd.DataFrame, lam: float, experts=EXPERTS, tau: float = 1.0) -> np.ndarray:
    X = np.nan_to_num(X_of(tr, experts))             # a missing expert contributes its prior mean 0
    T = tr.rna_type.to_numpy()
    Z = np.hstack([X] + [X * (T == t)[:, None] for t in TYPES])
    y = tr.y_z.to_numpy()
    ok = np.isfinite(y)
    Z, y = Z[ok], y[ok]
    sw = np.sqrt(1.0 / tr[ok].groupby("assay").y_z.transform("size").to_numpy())
    k = len(experts)
    pen = np.r_[np.full(k, 1 / tau ** 2), np.full(k * len(TYPES), 1 / lam ** 2)]
    Zw = Z * sw[:, None]
    return np.linalg.solve(Zw.T @ Zw + np.diag(pen), Zw.T @ (y * sw))


def hier_weights(theta: np.ndarray, rna_type: str, experts=EXPERTS) -> np.ndarray:
    k = len(experts)
    return theta[:k] + theta[k * (1 + TYPES.index(rna_type)): k * (2 + TYPES.index(rna_type))]


def hier_predict(df: pd.DataFrame, theta: np.ndarray, experts=EXPERTS) -> np.ndarray:
    """Posterior mean of y with each assay's weights; missing experts drop out (contribute 0)."""
    out = np.empty(len(df))
    for t, idx in df.groupby("rna_type").indices.items():
        out[idx] = np.nan_to_num(X_of(df.iloc[idx], experts)) @ hier_weights(theta, t, experts)
    return out


# ------------------------------------------------------------------ evaluation
def spearman(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(x[ok], y[ok]).correlation)


def partial(x, y, c) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan
    X, Y, C = (stats.rankdata(v[ok]) for v in (x, y, c))
    if len(np.unique(C)) < 2:
        return float(stats.spearmanr(X, Y).correlation)
    A = np.c_[np.ones(len(C)), C]
    r = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return float(stats.spearmanr(r(X), r(Y)).correlation)


def score_assays(df: pd.DataFrame, pred: np.ndarray, name: str) -> list[dict]:
    rows = []
    for a, idx in df.groupby("assay").indices.items():
        sub = df.iloc[idx]
        p = pred[idx]
        rows.append(dict(assay=a, rna_type=sub.rna_type.iloc[0], fam=sub.fam.iloc[0], model=name,
                         rho=spearman(p, sub.y.to_numpy(float)),
                         rho_p=partial(p, sub.y.to_numpy(float), -sub.n_mut.to_numpy(float))))
    return rows


def macro(R: pd.DataFrame, col="rho") -> float:
    tm = [R[R.rna_type == t][col].mean() for t in TYPES]
    tm = [v for v in tm if pd.notna(v)]
    return float(np.mean(tm)) if tm else np.nan


def hier_logo(A: pd.DataFrame, experts=EXPERTS) -> tuple[np.ndarray, list]:
    """Nested leave-one-family-group-out predictions for poe_hier; lam chosen in the inner loop."""
    pred = np.full(len(A), np.nan)
    chosen = []
    groups = list(A.fam.unique())
    for g in groups:
        tr_mask = (A.fam != g).to_numpy()
        tr = A[tr_mask]
        best = None
        for lam in LAMS:
            inner = []
            for h in tr.fam.unique():
                i_tr, i_te = tr[tr.fam != h], tr[tr.fam == h]
                th = fit_hier(i_tr, lam, experts)
                inner += score_assays(i_te.reset_index(drop=True),
                                      hier_predict(i_te.reset_index(drop=True), th, experts), "x")
            m = macro(pd.DataFrame(inner))
            if best is None or m > best[1]:
                best = (lam, m)
        chosen.append(best[0])
        th = fit_hier(tr, best[0], experts)
        te = A[~tr_mask]
        pred[~tr_mask] = hier_predict(te.reset_index(drop=True), th, experts)
    return pred, chosen


def run_all(A: pd.DataFrame, experts=EXPERTS) -> pd.DataFrame:
    rows = []
    X = X_of(A, experts)
    for e in experts:
        rows += score_assays(A, A[e + "_z"].to_numpy(), e)
    rows += score_assays(A, poe(X, np.ones(len(experts))), "poe_equal")
    fa = np.full(len(A), np.nan)
    for a, idx in A.groupby("assay").indices.items():
        fa[idx] = poe(X[idx], fa_weights(X[idx]))
    rows += score_assays(A, fa, "poe_fa")
    hp, chosen = hier_logo(A, experts)
    rows += score_assays(A, hp, "poe_hier")
    print(f"  poe_hier lambda chosen per left-out group: {chosen}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=None)
    a = ap.parse_args()
    A = load("dev")
    print(f"{A.assay.nunique()} dev assays, {len(A):,} variants, {A.fam.nunique()} family groups; "
          f"experts {EXPERTS}")
    R = run_all(A)
    R.to_csv(ROOT / "results/combine_experts_dev.csv", index=False)
    pd.set_option("display.width", 200)
    S = pd.DataFrame({m: {**{t: R[(R.model == m) & (R.rna_type == t)].rho.mean() for t in TYPES},
                          "macro": macro(R[R.model == m]), "macro_count_controlled": macro(R[R.model == m], "rho_p")}
                      for m in R.model.unique()}).T.sort_values("macro", ascending=False)
    print("\n=== development, leaderboard metric (poe_hier is leave-one-family-group-out) ===")
    print(S.to_string(float_format=lambda v: f"{v: .4f}"))
    P = R.pivot(index="assay", columns="model", values="rho")
    print("\n=== per assay ===")
    print(P.to_string(float_format=lambda v: f"{v: .3f}"))
    if a.freeze:
        lam_rule = {}
        cfg = dict(experts=EXPERTS, types=TYPES, lams=LAMS, n_dev_assays=int(A.assay.nunique()))
        best = None
        for lam in LAMS:  # lam for the frozen fit: leave-one-group-out over ALL dev groups
            rows = []
            for g in A.fam.unique():
                tr, te = A[A.fam != g], A[A.fam == g].reset_index(drop=True)
                rows += score_assays(te, hier_predict(te, fit_hier(tr, lam), EXPERTS), "x")
            lam_rule[lam] = macro(pd.DataFrame(rows))
            if best is None or lam_rule[lam] > lam_rule[best]:
                best = lam
        th = fit_hier(A, best)
        cfg.update(lam=best, lam_logo_macro=lam_rule, theta=th.tolist(),
                   weights={t: hier_weights(th, t).tolist() for t in TYPES})
        Path(a.freeze).parent.mkdir(parents=True, exist_ok=True)
        Path(a.freeze).write_text(json.dumps(cfg, indent=2))
        print(f"\nfrozen -> {a.freeze}: lam {best}, weights {cfg['weights']}")


if __name__ == "__main__":
    main()
