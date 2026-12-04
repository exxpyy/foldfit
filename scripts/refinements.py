#!/usr/bin/env python3
"""PREREG Amendment 11: two readout refinements, evaluated on the development set only.

Both borrow a move from the deep-generative-model literature (Lopez et al. 2018) without its neural
network, which the course rules forbid.

  --option gate    Amendment 11 AR. One shared scalar amortizes the folding expert's weight onto a
                   label-free assay covariate:  w_{a,bhatt} = mu_bhatt + beta * z_a,  beta ~ N(0,1).
                   Amendment 6 AD tested the free-block version of the same idea and lost on
                   development; this is the one-parameter version. beta = 0 recovers Amendment 6 AA.

  --option tdist   Amendment 11 AS. The readouts are quantized (111,417 variants on 156 distinct
                   values in one assay), so per-variant precision varies by orders of magnitude and
                   the Gaussian likelihood ignores it. Raw counts are not published, so the
                   identifiable form is a Gaussian scale mixture:
                       y_ai | u_ai ~ N(x' w_a, sigma^2 / u_ai),  u_ai ~ Gamma(nu/2, nu/2)
                   which marginalizes to a Student-t and is fitted by EM. nu -> inf is the Gaussian.

Selection (lambda, and the covariate or nu) is nested leave-one-family-group-out, exactly as
Amendment 6 AA. Nothing here touches the held-out assays or the benchmark set.

  python scripts/refinements.py --option gate
  python scripts/refinements.py --option tdist
"""
from __future__ import annotations

import argparse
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

POOL, TYPES, LAMS, TAU = hl.POOL, ce.TYPES, hl.LAMS, hl.TAU
BHATT = POOL.index("bhatt")
COVS = ["log_depth", "has_rfam"]          # Amendment 11 AR, both declared in advance
NUS = [2.0, 4.0, 8.0, 16.0, 32.0, np.inf]  # Amendment 11 AS
BETA_SD = 1.0                              # beta ~ N(0, 1), as registered
EM_ITERS = 25
SEED = 562


# ----------------------------------------------------------------- shared data loading
def load_dev():
    A = ce.load("dev", POOL)
    A["fam"] = A["fam"].astype(str)
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").set_index("assay_id")
    packs = {}
    for assay, idx in A.groupby("assay").indices.items():
        d = A.iloc[idx]
        X = np.nan_to_num(ce.X_of(d, POOL))
        y = d.y_z.to_numpy(float)
        ok = np.isfinite(y)
        r = reg.loc[assay]
        packs[assay] = dict(
            X=X[ok], y=y[ok], n=int(ok.sum()), rna_type=d.rna_type.iloc[0], fam=d.fam.iloc[0],
            pattern=hl.pattern_of(d, POOL),
            log_depth=float(np.log1p(float(r.alignment_depth or 0.0))),
            has_rfam=float(pd.notna(r.rfam_family)),
        )
    return A, packs


def standardize(packs, assays, cov):
    """z_a from TRAINING assays only, so the scaling never sees the held-out fold."""
    v = np.array([packs[a][cov] for a in assays], float)
    mu, sd = v.mean(), v.std()
    sd = sd if sd > 1e-9 else 1.0
    return {a: (packs[a][cov] - mu) / sd for a in packs}


# ----------------------------------------------------------------- option: gate
def gate_grams(packs, z, assays, u=None):
    """Per-assay Grams of the design [experts | z_a * bhatt]; width k+1."""
    k = len(POOL)
    out = {}
    for a in assays:
        p = packs[a]
        Xe = np.concatenate([p["X"], (z[a] * p["X"][:, BHATT])[:, None]], axis=1)
        w = (np.ones(p["n"]) if u is None else u[a]) / max(p["n"], 1)
        Xw = Xe * w[:, None]
        out[a] = dict(G=Xe.T @ Xw, b=Xw.T @ p["y"], rna_type=p["rna_type"], fam=p["fam"])
    return out


def gate_fit(G, assays, lam, tau=TAU):
    """MAP for [mu (k), delta_type (3k), beta (1)]."""
    k = len(POOL)
    nb = 1 + len(TYPES)
    P = nb * k + 1
    M, v = np.zeros((P, P)), np.zeros(P)
    for a in assays:
        g = G[a]
        # parameter slice -> design-column slice
        loads = [(slice(0, k), slice(0, k)),
                 (slice((1 + TYPES.index(g["rna_type"])) * k,
                        (2 + TYPES.index(g["rna_type"])) * k), slice(0, k)),
                 (slice(nb * k, nb * k + 1), slice(k, k + 1))]
        for ps, cs in loads:
            v[ps] += g["b"][cs]
            for qs, ds in loads:
                M[ps, qs] += g["G"][cs, ds]
    pen = np.r_[np.full(k, 1 / tau ** 2), np.full(k * len(TYPES), 1 / lam ** 2),
                [1 / BETA_SD ** 2]]
    return np.linalg.solve(M + np.diag(pen), v)


def gate_weights(theta, rna_type, z_a):
    k = len(POOL)
    w = theta[:k] + theta[(1 + TYPES.index(rna_type)) * k:(2 + TYPES.index(rna_type)) * k]
    w = w.copy()
    w[BHATT] += theta[-1] * z_a
    return w


def run_gate(packs, groups):
    rows, picks = [], []
    for g in groups:
        tr = [a for a in packs if packs[a]["fam"] != g]
        te = [a for a in packs if packs[a]["fam"] == g]
        best = None
        for cov in COVS:
            z = standardize(packs, tr, cov)
            for lam in LAMS:
                inner = []
                for h in sorted({packs[a]["fam"] for a in tr}):
                    itr = [a for a in tr if packs[a]["fam"] != h]
                    th = gate_fit(gate_grams(packs, z, itr), itr, lam)
                    for a in [a for a in tr if packs[a]["fam"] == h]:
                        p = packs[a]
                        pr = p["X"] @ gate_weights(th, p["rna_type"], z[a])
                        inner.append(dict(rna_type=p["rna_type"],
                                          rho=ce.spearman(pr, p["y"])))
                m = lb.macro_of(pd.DataFrame(inner), "rho")
                if best is None or m > best[2]:
                    best = (cov, lam, m)
        cov, lam, _ = best
        z = standardize(packs, tr, cov)
        th = gate_fit(gate_grams(packs, z, tr), tr, lam)
        picks.append(dict(fam=g, cov=cov, lam=lam, beta=float(th[-1]), inner_macro=float(best[2])))
        print(f"  {g:34s} cov {cov:10s} lambda {lam:<5} beta {th[-1]:+.4f}", flush=True)
        for a in te:
            p = packs[a]
            pr = p["X"] @ gate_weights(th, p["rna_type"], z[a])
            rows.append(dict(assay=a, rna_type=p["rna_type"], fam=g, z=z[a],
                             rho=ce.spearman(pr, p["y"]),
                             rho_p=np.nan))
    return pd.DataFrame(rows), picks


# ----------------------------------------------------------------- option: Student-t
def t_em(packs, assays, lam, nu, iters=EM_ITERS):
    """EM for the Gaussian scale mixture. nu = inf is one plain weighted least-squares fit."""
    u = {a: np.ones(packs[a]["n"]) for a in assays}
    th = None
    for it in range(1 if not np.isfinite(nu) else iters):
        G = {}
        for a in assays:
            p = packs[a]
            w = u[a] / max(p["n"], 1)
            Xw = p["X"] * w[:, None]
            G[a] = dict(G=p["X"].T @ Xw, b=Xw.T @ p["y"], rna_type=p["rna_type"],
                        fam=p["fam"], pattern=p["pattern"])
        th = hl.fit(G, assays, lam)
        if not np.isfinite(nu):
            break
        # E step: residuals, a single pooled scale (y is rint-transformed per assay), then u
        ss, nn = 0.0, 0
        res = {}
        for a in assays:
            p = packs[a]
            r = p["y"] - p["X"] @ hl.weights_for(th, dict(rna_type=p["rna_type"],
                                                          pattern=p["pattern"]), POOL, False)
            res[a] = r
            ss += float((u[a] * r ** 2).sum()); nn += len(r)
        sig2 = max(ss / max(nn, 1), 1e-12)
        u = {a: (nu + 1.0) / (nu + res[a] ** 2 / sig2) for a in assays}
    return th


def run_tdist(packs, groups):
    rows, picks = [], []
    for g in groups:
        tr = [a for a in packs if packs[a]["fam"] != g]
        te = [a for a in packs if packs[a]["fam"] == g]
        best = None
        for nu in NUS:
            for lam in LAMS:
                inner = []
                for h in sorted({packs[a]["fam"] for a in tr}):
                    itr = [a for a in tr if packs[a]["fam"] != h]
                    th = t_em(packs, itr, lam, nu)
                    for a in [a for a in tr if packs[a]["fam"] == h]:
                        p = packs[a]
                        pr = p["X"] @ hl.weights_for(th, dict(rna_type=p["rna_type"],
                                                              pattern=p["pattern"]), POOL, False)
                        inner.append(dict(rna_type=p["rna_type"], rho=ce.spearman(pr, p["y"])))
                m = lb.macro_of(pd.DataFrame(inner), "rho")
                if best is None or m > best[2]:
                    best = (nu, lam, m)
        nu, lam, _ = best
        th = t_em(packs, tr, lam, nu)
        picks.append(dict(fam=g, nu=float(nu), lam=lam, inner_macro=float(best[2])))
        print(f"  {g:34s} nu {nu:<6} lambda {lam:<5} inner {best[2]:+.4f}", flush=True)
        for a in te:
            p = packs[a]
            pr = p["X"] @ hl.weights_for(th, dict(rna_type=p["rna_type"],
                                                  pattern=p["pattern"]), POOL, False)
            rows.append(dict(assay=a, rna_type=p["rna_type"], fam=g,
                             rho=ce.spearman(pr, p["y"]), rho_p=np.nan))
    return pd.DataFrame(rows), picks


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--option", required=True, choices=["gate", "tdist"])
    a = ap.parse_args()
    A, packs = load_dev()
    groups = sorted({p["fam"] for p in packs.values()})
    print(f"{len(packs)} development assays, {len(groups)} family groups, "
          f"{sum(p['n'] for p in packs.values()):,} variants", flush=True)
    print(f"baseline to beat (Amendment 6 AA on dev, PREREG AT): macro 0.2853\n", flush=True)

    O, picks = (run_gate if a.option == "gate" else run_tdist)(packs, groups)
    macro = lb.macro_of(O, "rho")
    O.to_csv(ROOT / f"results/refine_{a.option}_dev.csv", index=False)
    (ROOT / f"results/refine_{a.option}_picks.json").write_text(
        json.dumps(picks, indent=1, default=float))

    pd.set_option("display.width", 220)
    print("\n=== out-of-fold per assay ===")
    print(O.sort_values("rho").to_string(index=False, float_format=lambda v: f"{v: .4f}"))
    print(f"\n=== DEVELOPMENT MACRO: {macro:.4f}   baseline 0.2853   "
          f"difference {macro - 0.2853:+.4f} ===")
    print("  per type: " + "  ".join(
        f"{t} {O[O.rna_type == t].rho.mean():+.4f}" for t in TYPES if (O.rna_type == t).any()))
    verdict = ("ACCEPTED on development (raises the macro); PREREG AT then allows one run against "
               "the benchmark aggregations" if macro > 0.2853 else
               "DECLINED on development (does not raise the macro); PREREG AT forbids running it "
               "against the benchmark set")
    print(f"  -> {verdict}")
    print(f"-> results/refine_{a.option}_dev.csv")


if __name__ == "__main__":
    main()
