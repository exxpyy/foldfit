#!/usr/bin/env python3
"""Approach 3: fit the energy corrections theta and the soft reward gamma by MAP on DEVELOPMENT assays.

Model (src/foldfit/models/energetics.py): score_{theta,gamma}(x) = log Z^soft - log Z under
E_Turner + theta . f, relative to WT. Observation model per assay a:

    y_ai ~ Normal( h_a(score(x_ai)), sigma_a^2 ),   h_a(s) = b0 + b1 sigmoid(k (s - c)),  b1, k > 0

with y rank-inverse-normal transformed within the assay (over all its variants) and h_a monotone
increasing, so a higher score always means predicted fitter. The readout (b0, b1, k, c, sigma_a)
is profiled out per assay at every theta; by the envelope theorem the gradient of the profiled
log-likelihood is the partial gradient at the fitted readout, and the chain rule sends it through
d score / d theta = -(E_soft[f] - E[f]) / RT (the base-pair-probability identity).

Prior: theta_k ~ N(0, 0.5^2) kcal/mol (corrections shrink toward Turner 2004); gamma flat on
[0.1, 3]. MAP by L-BFGS-B. Each assay contributes a fixed random subsample of m variants (seed
562), so every assay carries the same weight, as in the leaderboard metric.

Laplace approximation: the Hessian of the negative log posterior at the MAP, by central
differences of the analytic gradient, gives approximate posterior SDs for theta and gamma.

Usage:
  python scripts/run_energetics.py --workers 31 --m 300 --out configs/energetics.json
  python scripts/run_energetics.py --leave-out-group "hammerhead" --out configs/energetics_logo/hammerhead.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402
from scipy.special import expit  # noqa: E402

from foldfit.models import energetics as en  # noqa: E402
from foldfit.structures import db_to_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRIOR_SD = 0.5
GAMMA_BOUNDS = (0.1, 3.0)
THETA_BOUNDS = (-1.0, 1.0)  # 2 prior SDs; beyond it long RNAs (Soo, 425 nt) overflow the pf

_TASKS = None  # list of (seq, ref_pairs); set in each worker


def _init(tasks):
    global _TASKS, _MAPS
    _TASKS = tasks
    _MAPS = {}


def _work(args):
    i, params = args
    seq, pairs = _TASKS[i]
    if seq not in _MAPS:
        if len(_MAPS) > 64:
            _MAPS.clear()
        _MAPS[seq] = en.feature_maps(seq)
    s, g = en.score_and_grad(seq, pairs, params[:en.K], params[en.K], maps=_MAPS[seq])
    return s, g


def rint(x):
    x = np.asarray(x, float)
    return stats.norm.ppf((stats.rankdata(x) - 0.5) / len(x))


def build(m: int, leave_out: str | None, seed=562):
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    ref = pd.read_csv(ROOT / "data/processed/reference_structures.csv").set_index("assay_id")
    reg = reg[reg.split == "dev"]
    if leave_out:
        assert leave_out in set(reg.family_group), leave_out
        reg = reg[reg.family_group != leave_out]
    tasks, assays = [], []
    for _, r in reg.iterrows():
        d = pd.read_parquet(ROOT / f"data/processed/scores/{r.assay_id}.parquet",
                            columns=["mutant", "sequence", "y"])
        d = d[np.isfinite(d.y)].reset_index(drop=True)
        d["y_z"] = rint(d.y)
        sub = d.sample(min(m, len(d)), random_state=seed)
        pairs = db_to_pairs(r.ref_structure)
        wt = ref.loc[r.assay_id, "wt_seq"]
        start = len(tasks)
        tasks.append((wt, pairs))
        tasks += [(s, pairs) for s in sub.sequence]
        assays.append(dict(assay=r.assay_id, wt=start, idx=np.arange(start + 1, len(tasks)),
                           y=sub.y_z.to_numpy()))
    return tasks, assays


def fit_readout(s, y, init=None):
    """Least-squares monotone sigmoid readout; returns params, fitted h, h', RSS."""
    sd = np.std(s) + 1e-9
    x0 = init if init is not None else np.array([y.min(), np.ptp(y), np.log(1.0 / sd), np.median(s)])

    def resid(p):
        b0, b1, lk, c = p
        return b0 + b1 * expit(np.exp(lk) * (s - c)) - y

    lo = np.array([-10, 1e-3, np.log(1e-3 / sd), s.min() - 5 * sd], float)
    hi = np.array([10, 20, np.log(1e3 / sd), s.max() + 5 * sd], float)
    margin = 1e-6 * (hi - lo)
    x0 = np.minimum(np.maximum(np.asarray(x0, float), lo + margin), hi - margin)
    try:
        r = optimize.least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=500)
    except ValueError as e:
        raise ValueError(f"readout fit: x0 {x0} lo {lo} hi {hi} s [{s.min()}, {s.max()}]") from e
    b0, b1, lk, c = r.x
    sig = expit(np.exp(lk) * (s - c))
    h = b0 + b1 * sig
    dh = b1 * np.exp(lk) * sig * (1 - sig)
    return r.x, h, dh, float(((y - h) ** 2).sum())


class Objective:
    def __init__(self, tasks, assays, pool):
        self.tasks, self.assays, self.pool = tasks, assays, pool
        self.readouts = {}
        self.trace = []

    def scores(self, params):
        out = self.pool.map(_work, [(i, params) for i in range(len(self.tasks))], chunksize=4)
        S = np.array([o[0] for o in out])
        G = np.array([o[1] for o in out])
        return S, G

    def __call__(self, x):
        t0 = time.time()
        params = en.on_grid(x)
        S, G = self.scores(params)
        if not (np.isfinite(S).all() and np.isfinite(G).all()):
            # a partition function overflowed at an extreme step: reject it so the line search
            # backtracks (a value worse than every evaluation so far, gradient pointing back)
            bad = int((~np.isfinite(S)).sum())
            print(f"  [rejected] {bad} non-finite scores at theta {np.round(params, 2).tolist()}", flush=True)
            worst = max(t["neg_log_post"] for t in self.trace)
            return worst + 1e3, -(x - self.trace[0]["params"]) * 1e3
        ll, grad = 0.0, np.zeros(en.K + 1)
        per = {}
        for a in self.assays:
            s = S[a["idx"]] - S[a["wt"]]
            ds = G[a["idx"]] - G[a["wt"]]
            y = a["y"]
            # the profiled likelihood must be a function of theta alone, so the readout is fit from
            # a fixed default start and from the previous optimum, keeping the better of the two
            fits = [fit_readout(s, y)]
            if a["assay"] in self.readouts:
                fits.append(fit_readout(s, y, self.readouts[a["assay"]]))
            p, h, dh, rss = min(fits, key=lambda t: t[3])
            self.readouts[a["assay"]] = p
            m = len(y)
            ll += -0.5 * m * np.log(rss / m)
            grad += ((m / rss) * (y - h) * dh) @ ds
            per[a["assay"]] = float(stats.spearmanr(s, y).correlation)
        th = params[:en.K]
        lp = -0.5 * (th ** 2).sum() / PRIOR_SD ** 2
        glp = np.r_[-th / PRIOR_SD ** 2, 0.0]
        f = -(ll + lp)
        g = -(grad + glp)
        self.trace.append(dict(neg_log_post=float(f), params=params.tolist(),
                               median_spearman=float(np.median(list(per.values()))),
                               per_assay_spearman=per, seconds=time.time() - t0))
        print(f"  [{len(self.trace):3d}] -logpost {f:12.3f}  median rho {np.median(list(per.values())):.4f}  "
              f"theta {np.round(th, 2).tolist()} gamma {params[en.K]:.2f}  ({time.time() - t0:.0f}s)",
              flush=True)
        return f, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--m", type=int, default=300)
    ap.add_argument("--gamma0", type=float, default=1.0)
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--leave-out-group", default=None)
    ap.add_argument("--laplace", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks, assays = build(a.m, a.leave_out_group)
    print(f"{len(assays)} dev assays, {len(tasks)} sequences (m = {a.m} per assay + WT); "
          f"leave out: {a.leave_out_group}", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(tasks,)) as pool:
        obj = Objective(tasks, assays, pool)
        x0 = np.r_[np.zeros(en.K), a.gamma0]
        f0, _ = obj(x0)
        base = obj.trace[-1]
        bounds = [THETA_BOUNDS] * en.K + [GAMMA_BOUNDS]
        res = optimize.minimize(obj, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                                options=dict(maxiter=a.maxiter, ftol=1e-7, gtol=1e-3))
        x = en.on_grid(res.x)
        out = dict(features=en.FEATURES + ["gamma"], params=x.tolist(),
                   theta=dict(zip(en.FEATURES, x[:en.K].tolist())), gamma=float(x[en.K]),
                   neg_log_post=float(res.fun), neg_log_post_at_turner=float(f0),
                   start=base, converged=bool(res.success), message=str(res.message),
                   n_assays=len(assays), m=a.m, leave_out_group=a.leave_out_group,
                   prior_sd=PRIOR_SD, trace=obj.trace)
        if a.laplace:  # Hessian of -log posterior by central differences of the analytic gradient
            h = 0.03
            H = np.zeros((len(x), len(x)))
            for k in range(len(x)):
                e = np.zeros(len(x))
                e[k] = h
                H[k] = (obj(x + e)[1] - obj(x - e)[1]) / (2 * h)
            H = 0.5 * (H + H.T)
            cov = np.linalg.pinv(H)
            out["laplace_sd"] = dict(zip(en.FEATURES + ["gamma"], np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()))
            out["hessian"] = H.tolist()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\nMAP: theta {out['theta']}  gamma {out['gamma']:.2f}  converged {out['converged']}")
    print(f"-log posterior: Turner(gamma0) {f0:.2f} -> MAP {res.fun:.2f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
