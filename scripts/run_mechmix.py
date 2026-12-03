"""MechMix (Approaches 4 + 5) on DEVELOPMENT assays: identifiability, T1, T2, T3 (see results/PREREG.md).

Usage: python scripts/run_mechmix.py --score soft_2.0 [--workers 10] [--assays ...]
Writes: results/mechmix/<assay>.json and results/mechmix/<assay>_positions.csv
"""
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu

from foldfit.data import parse_mutant, registry
from foldfit.evaluate import auroc, partial_spearman, rint, spearman
from foldfit.evo import PSSM
from foldfit.models import mechmix as mm
from foldfit.structures import CANONICAL, db_to_pairs

OUT = "results/mechmix"
SEED = 562


def prepare(a, score):
    reg = registry()
    d = pd.read_parquet(f"data/processed/scores/{a}.parquet")
    d = d[(d.n_mut <= 2) & np.isfinite(d.y)].reset_index(drop=True)
    muts = d.mutant.map(parse_mutant)
    pos = np.array([[m[0][1], m[1][1] if len(m) > 1 else -1] for m in muts])
    pos = np.sort(np.where(pos < 0, 10**9, pos), axis=1)
    pos = np.where(pos == 10**9, -1, pos)
    L = int(reg.loc[a, "length"])

    def latent(col):
        s = d[col].to_numpy(float).copy()
        fin = np.isfinite(s)
        s[~fin] = s[fin].min() - 5 * s[fin].std()
        return s / (s.std() + 1e-12)

    S = latent(score)
    y = rint(d.y.to_numpy())
    mtypes = {}
    midx = np.array([[mtypes.setdefault((t[1], t[2]), len(mtypes)) for t in m] + ([-1] if len(m) == 1 else []) for m in muts])
    return d, muts, pos, L, S, y, midx, latent


def identifiability(data, full, seed):
    p = full.params
    pi_sim = p["pi"] if 0.05 <= p["pi"] <= 0.95 else 0.2
    rng = np.random.default_rng(seed)
    z = rng.random(data.L) < pi_sim
    nz = z[data.pos[:, 0]] + np.where(data.pos[:, 1] >= 0, z[np.maximum(data.pos[:, 1], 0)], 0)
    ysim = mm.h_fun(data.S + p["delta"] * nz, p["b0"], p["b1"], p["k"], p["c"]) + rng.normal(0, p["sigma"], len(data.y))
    sim = mm.Data(ysim, data.S, data.pos, data.L)
    f = mm.fit(sim, n_restarts=10, seed=seed)
    obs = sim.observed
    return dict(pi_sim=pi_sim, delta_sim=p["delta"], pi_hat=f.params["pi"],
                auroc_z=auroc(f.q[obs], z[obs]), n_pos=int(obs.sum()))


def t1_cv(data, midx, n_types, k=5, seed=SEED):
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, k, len(data.y))
    lpd = {m: np.empty(len(data.y)) for m in ["mixture", "ensemble_only", "site_only", "additive_ge"]}
    rho = {m: np.empty(len(data.y)) for m in lpd}
    for f in range(k):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        dtr, dte = data.subset(tr), data.subset(te)
        for mode in ["mixture", "ensemble_only", "site_only"]:
            fit = mm.unseen_positions_to_prior(mm.fit(dtr, mode=mode, seed=seed + f), dtr)
            mean, l = mm.predict(dte, fit)
            lpd[mode][te], rho[mode][te] = l, mean
        g = mm.fit_ge(data.y[tr], midx[tr], n_types)
        mean, l = mm.predict_ge(g, midx[te], data.y[te])
        lpd["additive_ge"][te], rho["additive_ge"][te] = l, mean
    return {m: dict(mean_lpd=float(lpd[m].mean()), spearman=spearman(rho[m], data.y)) for m in lpd}


def t2_doubles(a, d, muts, data, latent, ref_db):
    sgl, dbl = np.where(data.single)[0], np.where(~data.single)[0]
    dtr, dte = data.subset(sgl), data.subset(dbl)
    out = {}
    mix = mm.unseen_positions_to_prior(mm.fit(dtr, mode="mixture"), dtr)
    ens = mm.fit(dtr, mode="ensemble_only")
    mfe_data = mm.Data(data.y, latent("S4"), data.pos, data.L)
    mfe = mm.fit(mfe_data.subset(sgl), mode="ensemble_only")

    # additive baseline: beta_m = h^-1(y_m) with the readout h learned (ensemble-only) from the same singles
    p = ens.params
    single_mut = {(m[0][1], m[0][2]): data.y[i] for i, m in zip(range(len(muts)), muts) if len(m) == 1}
    lo, hi = p["b0"] + 1e-3 * p["b1"], p["b0"] + (1 - 1e-3) * p["b1"]
    hinv = lambda yv: (logit((np.clip(yv, lo, hi) - p["b0"]) / p["b1"]) - p["c"]) / p["k"]
    beta = {m: hinv(v) for m, v in single_mut.items()}
    dmuts = [muts[i] for i in dbl]
    have = np.array([all((t[1], t[2]) in beta for t in m) for m in dmuts])
    add_lat = np.array([sum(beta.get((t[1], t[2]), 0.0) for t in m) for m in dmuts])
    y_add = mm.h_fun(add_lat, p["b0"], p["b1"], p["k"], p["c"])

    # physics epistasis: measured single effects + the ensemble's predicted interaction (latent units of S)
    S_all = data.S
    s_single = {(m[0][1], m[0][2]): S_all[i] for i, m in enumerate(muts) if len(m) == 1}
    dS = np.array([S_all[i] - sum(s_single.get((t[1], t[2]), np.nan) for t in m) for i, m in zip(dbl, dmuts)])
    q = mix.q
    gate = np.array([(1 - q[m[0][1]]) * (1 - q[m[1][1]]) for m in dmuts])
    hpar = (p["b0"], p["b1"], p["k"], p["c"])
    preds = {"mechmix": mm.predict(dte, mix)[0], "ensemble_only": mm.predict(dte, ens)[0],
             "mfe_only": mm.predict(mfe_data.subset(dbl), mfe)[0], "additive": y_add,
             "additive+ensemble_epistasis": mm.h_fun(add_lat + np.nan_to_num(dS), *hpar),
             "additive+gated_epistasis": mm.h_fun(add_lat + np.nan_to_num(gate * dS), *hpar)}
    yd = data.y[dbl]
    eps = yd - y_add
    # predicted interactions in each method's own terms (no measured data involved)
    S4 = latent("S4")
    s4_single = {(m[0][1], m[0][2]): S4[i] for i, m in enumerate(muts) if len(m) == 1}
    eps_hat = {"ensemble_dS": dS, "gated_dS": gate * dS,
               "mfe_dS4": np.array([S4[i] - sum(s4_single.get((t[1], t[2]), np.nan) for t in m) for i, m in zip(dbl, dmuts)])}
    if "lm_evo2" in d and d.lm_evo2.notna().any():
        evo_single = {(m[0][1], m[0][2]): s for m, s in zip(muts, d.lm_evo2) if len(m) == 1}
        evo_d = d.lm_evo2.to_numpy()[dbl]
        eps_hat["evo2_ds"] = np.array([e - sum(evo_single.get((t[1], t[2]), np.nan) for t in m) for e, m in zip(evo_d, dmuts)])
        preds["evo2"] = evo_d
    have = have & np.all([np.isfinite(v) for v in eps_hat.values()], axis=0)

    # rescue events: doubles whose worse single is in the bottom quartile of singles; top 5% of epsilon
    q25 = np.quantile(data.y[sgl], 0.25)
    worse = np.array([min(single_mut.get((t[1], t[2]), np.inf) for t in m) for m in dmuts])
    elig = have & (worse <= q25)
    resc = np.zeros(len(dbl), bool)
    if elig.sum() >= 20:
        thr = np.quantile(eps[elig], 0.95)
        resc = elig & (eps >= thr)
    pairs = set(db_to_pairs(ref_db))
    restoring = np.array([(m[0][1], m[1][1]) in pairs and (m[0][2], m[1][2]) in CANONICAL for m in dmuts])

    out["n_singles"], out["n_doubles"] = int(len(sgl)), int(have.sum())
    out["spearman_doubles"] = {k: spearman(v[have], yd[have]) for k, v in preds.items()}
    out["partial_spearman_doubles_given_additive"] = {
        k: partial_spearman(v[have], yd[have], y_add[have][:, None]) for k, v in preds.items() if k != "additive"}
    out["spearman_epistasis"] = {k: spearman(v[have], eps[have]) for k, v in eps_hat.items()}
    out["n_rescue_eligible"], out["n_rescue"] = int(elig.sum()), int(resc.sum())
    out["n_rescue_pair_restoring"] = int((resc & restoring).sum())
    out["rescue_auroc"] = {k: auroc(v[elig], resc[elig]) for k, v in eps_hat.items()} if resc.any() else {}
    out["rescue_auroc_by_class"] = {}
    for cls, mask in [("pair_restoring", restoring), ("distal", ~restoring)]:
        sel = elig & (mask | ~resc)  # positives of this class vs all eligible non-rescues
        if (resc & mask).sum() >= 3:
            out["rescue_auroc_by_class"][cls] = {k: auroc(v[sel], resc[sel]) for k, v in eps_hat.items()}
    out["single_fit_params"] = {k: float(v) for k, v in mix.params.items()}
    return out


def t3_biology(a, data, full, d, muts, wt, ref_db):
    reg = registry()
    obs = data.observed
    q = full.q
    sgl = np.where(data.single)[0]
    q25 = np.quantile(data.y[sgl], 0.25) if len(sgl) else np.nan
    deleterious = sgl[data.y[sgl] <= q25]
    out = dict(frac_site_positions=float((q[obs] > 0.5).mean()), n_positions=int(obs.sum()),
               frac_deleterious_singles_at_site=float((q[data.pos[deleterious, 0]] > 0.5).mean()) if len(deleterious) else None)
    # positions with no single/double mutant keep their random EM initialization: report them as missing
    pos_df = pd.DataFrame({"position": np.arange(1, data.L + 1), "wt": list(wt), "q_site": np.where(obs, q, np.nan), "observed": obs,
                           "paired_in_ref": [c != "." for c in ref_db]})
    try:
        pos_df["conservation_bits"] = PSSM(a, wt).conservation()
        ok = obs & pos_df.conservation_bits.notna().to_numpy()
        out["spearman_q_vs_conservation"] = spearman(pos_df.conservation_bits[ok], q[ok])
    except FileNotFoundError:
        pass
    if reg.loc[a, "rna_type"] == "tRNA":
        pairs = db_to_pairs(ref_db)
        pt = {i for p in pairs for i in p}
        hairpins = sorted((i, j) for i, j in pairs if all(p not in pt for p in range(i + 1, j)))
        start = hairpins[1][0] + 1
        anti = [start + 2, start + 3, start + 4]
        pos_df["anticodon"] = pos_df.position.isin([p + 1 for p in anti])
        out["anticodon"] = "".join(wt[p] for p in anti)
        out["anticodon_q"] = [float(q[p]) if obs[p] else None for p in anti]
        anti_obs = [p for p in anti if obs[p]]
        others = [p for p in np.where(obs)[0] if p not in anti]
        out["anticodon_mwu_p"] = float(mannwhitneyu(q[anti_obs], q[others], alternative="greater").pvalue) if anti_obs else None
    out["frac_site_paired"] = float((q[obs & pos_df.paired_in_ref.to_numpy()] > 0.5).mean())
    out["frac_site_unpaired"] = float((q[obs & ~pos_df.paired_in_ref.to_numpy()] > 0.5).mean())
    return out, pos_df


def run_assay(args):
    a, score = args
    reg = registry()
    ref_db, wt = reg.loc[a, "ref_structure"], pd.read_csv("data/processed/reference_structures.csv").set_index("assay_id").loc[a, "wt_seq"]
    d, muts, pos, L, S, y, midx, latent = prepare(a, score)
    data = mm.Data(y, S, pos, L)
    res = dict(assay=a, score=score, n=len(y), n_single=int(data.single.sum()), n_double=int((~data.single).sum()))
    full = mm.fit(data, mode="mixture", seed=SEED)
    res["full_fit"] = {k: float(v) for k, v in full.params.items()}
    res["full_fit_elbo_monotone"] = bool(np.all(np.diff(full.elbo_trace) >= -1e-6 * np.abs(np.array(full.elbo_trace[1:]))))
    res["identifiability"] = identifiability(data, full, SEED)
    res["t1"] = t1_cv(data, midx, int(midx.max()) + 1)
    if data.single.sum() >= 30 and (~data.single).sum() >= 500:
        res["t2"] = t2_doubles(a, d, muts, data, latent, ref_db)
    res["t3"], pos_df = t3_biology(a, data, full, d, muts, wt, ref_db)
    os.makedirs(OUT, exist_ok=True)
    pos_df.to_csv(f"{OUT}/{a}_positions.csv", index=False)
    json.dump(res, open(f"{OUT}/{a}.json", "w"), indent=1, default=float)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--assays", nargs="*")
    ap.add_argument("--min-variants", type=int, default=100)
    args = ap.parse_args()
    reg = registry()
    dev = reg.index[reg.split == "dev"]
    todo = []
    for a in (args.assays or dev):
        assert reg.loc[a, "split"] == "dev", f"{a} is held-out: not run during development"
        n = (pd.read_parquet(f"data/processed/scores/{a}.parquet", columns=["n_mut"]).n_mut <= 2).sum()
        if n >= args.min_variants:
            todo.append((a, args.score))
    with Pool(args.workers) as pool:
        for a in pool.imap_unordered(run_assay, todo):
            print("done", a, flush=True)


if __name__ == "__main__":
    main()
