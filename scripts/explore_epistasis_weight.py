"""EXPLORATORY (development only): weight lambda on the ensemble-predicted interaction for double mutants.

Prediction from singles only: y_AB = h(beta_A + beta_B + lambda * dS_AB), with h and beta from the
ensemble-only fit on the same singles (as in run_mechmix.t2_doubles). lambda = 0 is the additive baseline,
lambda = 1 the pre-specified "additive + ensemble epistasis". A single lambda shared across development
assays would be frozen before any held-out evaluation.

Usage: python scripts/explore_epistasis_weight.py --score soft_2.0
Writes: results/explore_epistasis_weight_dev.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.special import logit

from foldfit.data import registry
from foldfit.evaluate import spearman
from foldfit.models import mechmix as mm

import importlib.util
spec = importlib.util.spec_from_file_location("run_mechmix", "scripts/run_mechmix.py")
rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)

LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="soft_2.0")
    a = ap.parse_args()
    reg = registry()
    rows = []
    for assay in reg.index[reg.split == "dev"]:
        d, muts, pos, L, S, y, midx, latent = rm.prepare(assay, a.score)
        data = mm.Data(y, S, pos, L)
        if data.single.sum() < 30 or (~data.single).sum() < 500:
            continue
        sgl, dbl = np.where(data.single)[0], np.where(~data.single)[0]
        ens = mm.fit(data.subset(sgl), mode="ensemble_only")
        p = ens.params
        lo, hi = p["b0"] + 1e-3 * p["b1"], p["b0"] + (1 - 1e-3) * p["b1"]
        hinv = lambda v: (logit((np.clip(v, lo, hi) - p["b0"]) / p["b1"]) - p["c"]) / p["k"]
        beta = {(m[0][1], m[0][2]): hinv(y[i]) for i, m in enumerate(muts) if len(m) == 1}
        s_single = {(m[0][1], m[0][2]): S[i] for i, m in enumerate(muts) if len(m) == 1}
        dm = [muts[i] for i in dbl]
        ok = np.array([all((t[1], t[2]) in beta for t in m) for m in dm])
        add = np.array([sum(beta.get((t[1], t[2]), 0.0) for t in m) for m in dm])
        dS = np.array([S[i] - sum(s_single.get((t[1], t[2]), 0.0) for t in m) for i, m in zip(dbl, dm)])
        for lam in LAMBDAS:
            pred = mm.h_fun(add + lam * dS, p["b0"], p["b1"], p["k"], p["c"])
            rows.append(dict(assay=assay, lam=lam, rho=spearman(pred[ok], y[dbl][ok])))
        print(assay, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("results/explore_epistasis_weight_dev.csv", index=False)
    W = R.pivot(index="assay", columns="lam", values="rho")
    gain = W.sub(W[0.0], axis=0)
    print(W.round(3).to_string())
    print("\nmedian gain over additive (lambda=0):\n", gain.median().round(4).to_string())
    print("\nassays improved:\n", (gain > 0).sum().to_string())


if __name__ == "__main__":
    main()
