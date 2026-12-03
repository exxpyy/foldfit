"""EXPLORATORY (development only): baseline-free robustness checks for Approach 5 (double mutants).

1. Rescue without an additive model: a double AB is a rescue if one single is deleterious (bottom quartile of
   singles) and y_AB exceeds BOTH singles by >= 0.5 (transformed-y SD units). Scored by each method's own
   predicted interaction: ensemble dS = S(AB) - S(A) - S(B), MFE dS4, Evo 2 ds = s_AB - s_A - s_B.
2. Plain additive baseline y_A + y_B (no fitted readout), plus one epistasis weight per interaction score:
   epsilon_AB = y_AB - y_A - y_B ~ Normal(lambda * dS_AB, sigma^2), lambda by pooled least squares (its MLE),
   leave-one-assay-out over development assays, so each assay's prediction uses lambda from the others.

Usage: python scripts/t2_robustness.py --score soft_2.0
Writes: results/t2_robustness_dev.csv, results/t2_robustness_dev.md
"""
import argparse

import numpy as np
import pandas as pd

from foldfit.data import parse_mutant, registry
from foldfit.evaluate import auroc, partial_spearman, rint, spearman
from foldfit.structures import CANONICAL, db_to_pairs


def assay_table(a, score):
    reg = registry()
    d = pd.read_parquet(f"data/processed/scores/{a}.parquet")
    d = d[(d.n_mut <= 2) & np.isfinite(d.y)].reset_index(drop=True)
    d["yt"] = rint(d.y.to_numpy())
    muts = d.mutant.map(parse_mutant)
    one = d.n_mut == 1
    key = lambda m: (m[1], m[2])
    sy = {key(m[0]): v for m, v, o in zip(muts, d.yt, one) if o}
    cols = {"ens": score, "mfe": "S4", "evo2": "lm_evo2"}
    sd = {}
    for k, c in cols.items():
        v = d[c].to_numpy(float).copy()
        fin = np.isfinite(v)
        v[~fin] = v[fin].min() - 5 * v[fin].std() if fin.any() else np.nan
        sd[k] = v / (np.nanstd(v) + 1e-12)
    single_s = {k: {key(m[0]): v for m, v, o in zip(muts, sd[k], one) if o} for k in cols}
    pairs = set(db_to_pairs(reg.loc[a, "ref_structure"]))
    rows = []
    for i in np.where(~one)[0]:
        m = muts[i]
        A, B = key(m[0]), key(m[1])
        if A not in sy or B not in sy:
            continue
        r = dict(assay=a, yA=sy[A], yB=sy[B], yAB=d.yt[i],
                 restoring=(m[0][1], m[1][1]) in pairs and (m[0][2], m[1][2]) in CANONICAL)
        for k in cols:
            r[f"d_{k}"] = sd[k][i] - single_s[k].get(A, np.nan) - single_s[k].get(B, np.nan)
        rows.append(r)
    t = pd.DataFrame(rows)
    q25 = np.quantile(list(sy.values()), 0.25)
    t["eligible"] = np.minimum(t.yA, t.yB) <= q25
    t["rescue"] = t.eligible & (t.yAB >= np.maximum(t.yA, t.yB) + 0.5)
    t["eps"] = t.yAB - t.yA - t.yB
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="soft_2.0")
    a = ap.parse_args()
    reg = registry()
    tabs = {}
    for x in reg.index[reg.split == "dev"]:
        n = pd.read_parquet(f"data/processed/scores/{x}.parquet", columns=["n_mut"]).n_mut
        if (n == 1).sum() >= 30 and (n == 2).sum() >= 500:
            tabs[x] = assay_table(x, a.score)
    ks = ["ens", "mfe", "evo2"]
    out = []
    for x, t in tabs.items():
        r = dict(assay=x, n_doubles=len(t), n_eligible=int(t.eligible.sum()), n_rescue=int(t.rescue.sum()),
                 n_rescue_restoring=int((t.rescue & t.restoring).sum()))
        e = t[t.eligible]
        for k in ks:
            ok = e[f"d_{k}"].notna()
            r[f"rescue_auroc_{k}"] = auroc(e[f"d_{k}"][ok], e.rescue[ok]) if e.rescue.any() else np.nan
            dist = ok & ~(e.rescue & e.restoring)
            r[f"rescue_auroc_distal_{k}"] = auroc(e[f"d_{k}"][dist], e.rescue[dist]) if (e.rescue & ~e.restoring).any() else np.nan
        add = t.yA + t.yB
        r["rho_additive"] = spearman(add, t.yAB)
        for k in ks:
            others = pd.concat([tabs[o] for o in tabs if o != x])
            oo = others[f"d_{k}"].notna()
            lam = float((others.eps[oo] * others[f"d_{k}"][oo]).sum() / (others[f"d_{k}"][oo] ** 2).sum())
            ok = t[f"d_{k}"].notna()
            pred = add[ok] + lam * t[f"d_{k}"][ok]
            r[f"lambda_loao_{k}"] = lam
            r[f"rho_add+{k}"] = spearman(pred, t.yAB[ok])
            r[f"gain_{k}"] = r[f"rho_add+{k}"] - spearman(add[ok], t.yAB[ok])
            r[f"eps_spearman_{k}"] = spearman(t[f"d_{k}"][ok], t.eps[ok])
            r[f"partial_{k}"] = partial_spearman(t[f"d_{k}"][ok].to_numpy(), t.yAB[ok].to_numpy(), add[ok].to_numpy()[:, None])
        out.append(r)
    R = pd.DataFrame(out)
    R.to_csv("results/t2_robustness_dev.csv", index=False)
    med = R.drop(columns="assay").median()
    lines = ["# Approach 5 robustness checks (development, exploratory)\n",
             "Rescue = one single in the bottom quartile and the double beating both singles by >= 0.5 SD (no additive model involved).\n",
             R[["assay", "n_doubles", "n_eligible", "n_rescue", "n_rescue_restoring"] + [f"rescue_auroc_{k}" for k in ks]
               + [f"rescue_auroc_distal_{k}" for k in ks]].round(3).to_markdown(index=False),
             f"\n\nPair-restoring share of rescues: {R.n_rescue_restoring.sum()}/{R.n_rescue.sum()} ({R.n_rescue_restoring.sum() / max(R.n_rescue.sum(), 1):.1%}).\n",
             "\nPlain additive baseline y_A + y_B, plus lambda x interaction (lambda leave-one-assay-out MLE):\n",
             R[["assay", "rho_additive"] + [f"rho_add+{k}" for k in ks] + [f"gain_{k}" for k in ks]
               + [f"partial_{k}" for k in ks] + [f"eps_spearman_{k}" for k in ks]].round(3).to_markdown(index=False),
             "\n\nMedians:\n\n" + med.round(4).to_frame("median").to_markdown(),
             "\n\nAssays where adding the interaction improves on additive: "
             + ", ".join(f"{k}: {(R[f'gain_{k}'] > 0).sum()}/{len(R)}" for k in ks)]
    open("results/t2_robustness_dev.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
