#!/usr/bin/env python3
"""Aims 2 and 3 under PREREG Amendment 3: G.1 (primary), C1, C2, C3 and the identifiability gate.

Everything uses the spike-and-slab model (src/foldfit/models/spikeslab.py) with S = bhatt, on
variants with 1-2 substitutions, y rank-inverse-normal transformed within the assay.

  G.1  position-level CV, full - site_only, per-variant log predictive density. Primary rule for
       never-seen positions: integrate beta_p over its prior (`--unseen integrate`); the plug-in
       rule is reported alongside. Read from run_spikeslab.py's summaries, which must exist.
  C1   the same, full - the better switch-off (max of ensemble_only and site_only), secondary.
  C2   assays with >= 30 singles and >= 1000 doubles. Fit the full model on SINGLES only. Its
       predicted epistasis for a double AB is the only non-additive term in its latent fitness,
       eps_hat = alpha_hat * (S_AB - S_A - S_B). Measured eps = y_AB - y_A - y_B (no fitted
       readout, so the 2026-10-25 additive-baseline flaw cannot recur). Rescue = one single in
       the bottom quartile of singles and y_AB >= max(y_A, y_B) + 0.5. Evo 2: s_AB - s_A - s_B.
  C3   Andreasson_2020 (glmS, held-out): one-sided Mann-Whitney, |q_p beta_p| at residues within
       4 A of GlcN6P (PDB 2Z75) greater than at other observed positions. On dev the same
       procedure is run on the tRNA anticodon as a sanity check.
  gate simulate an assay from its own full fit (pi_sim = fitted pi, or 0.2 if outside
       [0.05, 0.95]); refit; AUROC of q_p for the true z_p >= 0.8 (PREREG section 4, unchanged).

Statistics over assays: median; bootstrap over assays and over family groups (Amendment 2 H-bis),
2000 resamples, seed 562; wins; two-sided paired Wilcoxon. A claim passes only if the
family-group interval excludes 0.

Usage:
  python scripts/aim23_tests.py --split dev --workers 21
  python scripts/aim23_tests.py --split held-out --workers 10 --one-shot      # run ONCE
Writes results/aim23_<split>.json and results/aim23_<split>_{c2,gate,g1}.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, wilcoxon  # noqa: E402

from foldfit.data import parse_mutant, registry  # noqa: E402
from foldfit.evaluate import auroc, spearman  # noqa: E402
from foldfit.models import spikeslab as ss  # noqa: E402
from foldfit.structures import CANONICAL, db_to_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_spikeslab", ROOT / "scripts/run_spikeslab.py")
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

SEED = 562
SCORE = "bhatt"
GLMS = "Andreasson_2020_ribozyme"
B = 2000


# ---------------------------------------------------------------- per-assay work
def gate(data: ss.Data, f: ss.Fit, seed=SEED) -> dict:
    p = f.params
    pi_sim = p["pi"] if 0.05 <= p["pi"] <= 0.95 else 0.2
    rng = np.random.default_rng(seed)
    z = (rng.random(data.L) < pi_sim).astype(float)
    beta = rng.normal(0, p["tau"], data.L) * z
    phi = p["alpha"] * data.S + beta[data.pos[:, 0]] + np.where(
        data.single, 0.0, beta[np.maximum(data.pos[:, 1], 0)])
    y = ss.h_fun(phi, p["b0"], p["b1"], p["c"]) + rng.normal(0, p["sigma"], len(phi))
    sim = ss.Data(y=y, S=data.S, pos=data.pos, L=data.L)
    g = ss.fit(sim, mode="full", n_restarts=6, max_iter=120, seed=seed)
    obs = sim.observed
    return dict(pi_sim=pi_sim, alpha_sim=p["alpha"], tau_sim=p["tau"], sigma_sim=p["sigma"],
                pi_hat=g.params["pi"], alpha_hat=g.params["alpha"],
                auroc_q=auroc(g.q[obs], z[obs]),
                auroc_abs_qbeta=auroc(np.abs(g.q * g.beta)[obs], z[obs]),
                gate_pass=bool(auroc(g.q[obs], z[obs]) >= 0.8))


def c2(data: ss.Data, d: pd.DataFrame, muts, ref_db: str) -> dict:
    single = np.where(data.single)[0]
    fs = ss.fit(data.subset(single), mode="full", n_restarts=6, max_iter=120, seed=SEED)
    alpha = fs.params["alpha"]
    key = lambda t: (t[1], t[2])
    y1 = {key(muts[i][0]): data.y[i] for i in single}
    S1 = {key(muts[i][0]): data.S[i] for i in single}
    evo = d.lm_evo2.to_numpy(float) if "lm_evo2" in d else np.full(len(d), np.nan)
    e1 = {key(muts[i][0]): evo[i] for i in single}
    pairs = set(db_to_pairs(ref_db))
    rows = []
    for i in np.where(~data.single)[0]:
        A, Bm = key(muts[i][0]), key(muts[i][1])
        if A not in y1 or Bm not in y1:
            continue
        rows.append(dict(yA=y1[A], yB=y1[Bm], yAB=data.y[i],
                         eps_hat=alpha * (data.S[i] - S1[A] - S1[Bm]),
                         dS=data.S[i] - S1[A] - S1[Bm],
                         evo_hat=evo[i] - e1.get(A, np.nan) - e1.get(Bm, np.nan),
                         restoring=(muts[i][0][1], muts[i][1][1]) in pairs
                         and (muts[i][0][2], muts[i][1][2]) in CANONICAL))
    t = pd.DataFrame(rows)
    t["eps"] = t.yAB - t.yA - t.yB
    q25 = np.quantile(list(y1.values()), 0.25)
    t["eligible"] = np.minimum(t.yA, t.yB) <= q25
    t["rescue"] = t.eligible & (t.yAB >= np.maximum(t.yA, t.yB) + 0.5)
    both = t.eps_hat.notna() & t.evo_hat.notna()
    e = t[t.eligible & t.eps_hat.notna()]
    out = dict(alpha_singles=alpha, n_singles=len(single), n_doubles=int(len(t)),
               n_doubles_both_scored=int(both.sum()),
               rho_model=spearman(t.eps_hat[both], t.eps[both]),
               rho_evo2=spearman(t.evo_hat[both], t.eps[both]) if both.any() else np.nan,
               rho_model_all=spearman(t.eps_hat, t.eps),
               n_eligible=int(t.eligible.sum()), n_rescue=int(t.rescue.sum()),
               n_rescue_restoring=int((t.rescue & t.restoring).sum()))
    enough = e.rescue.sum() >= 3
    out["rescue_auroc_model"] = auroc(e.eps_hat, e.rescue) if enough else np.nan
    ee = e[e.evo_hat.notna()]
    out["rescue_auroc_evo2"] = auroc(ee.evo_hat, ee.rescue) if ee.rescue.sum() >= 3 else np.nan
    for cls, m in [("restoring", e.restoring), ("distal", ~e.restoring)]:
        sel = ~e.rescue | m          # this class's rescues against every eligible non-rescue
        out[f"rescue_auroc_model_{cls}"] = (auroc(e.eps_hat[sel], e.rescue[sel])
                                            if (e.rescue & m).sum() >= 3 else np.nan)
    return out


def position_test(f: ss.Fit, data: ss.Data, sites: np.ndarray) -> dict:
    """One-sided Mann-Whitney: |q beta| at `sites` (0-based) > at other observed positions."""
    obs = data.observed
    eff = np.abs(f.q * f.beta)
    s = np.zeros(data.L, bool)
    s[sites] = True
    a, b = eff[obs & s], eff[obs & ~s]
    signed_a, signed_b = -(f.q * f.beta)[obs & s], -(f.q * f.beta)[obs & ~s]
    if len(a) == 0 or len(b) == 0:
        return dict(n_site=int(len(a)), n_other=int(len(b)), p=np.nan)
    return dict(n_site=int(len(a)), n_other=int(len(b)),
                p=float(mannwhitneyu(a, b, alternative="greater").pvalue),
                auroc=auroc(eff[obs], s[obs]),
                median_site=float(np.median(a)), median_other=float(np.median(b)),
                p_signed=float(mannwhitneyu(signed_a, signed_b, alternative="greater").pvalue),
                auroc_signed=auroc(-(f.q * f.beta)[obs], s[obs]))


def anticodon(ref_db: str) -> list[int]:
    """Sprinzl 34-36 by the PREREG section 4 rule: loop offsets 2-4 of the second hairpin."""
    pairs = db_to_pairs(ref_db)
    pt = {i for p in pairs for i in p}
    hairpins = sorted((i, j) for i, j in pairs if all(p not in pt for p in range(i + 1, j)))
    start = hairpins[1][0] + 1
    return [start + 2, start + 3, start + 4]


def run_assay(a: str) -> dict:
    reg = registry()
    data, d = rs.prepare(a, SCORE)
    muts = d.mutant.map(parse_mutant).tolist()
    ref_db = reg.loc[a, "ref_structure"]
    res = dict(assay=a, rna_type=reg.loc[a, "rna_type"], family_group=reg.loc[a, "family_group"],
               n=int(len(data.y)), n_single=int(data.single.sum()),
               n_double=int((~data.single).sum()))
    f = ss.fit(data, mode="full", n_restarts=6, max_iter=120, seed=SEED)
    res["full"] = {k: float(v) for k, v in f.params.items()}
    res["gate"] = gate(data, f)
    if res["n_single"] >= 30 and res["n_double"] >= 1000:
        res["c2"] = c2(data, d, muts, ref_db)
    if a == GLMS:
        st = pd.read_csv(ROOT / "data/processed/site_annotations_glmS.csv")
        wt = pd.read_csv(ROOT / "data/processed/reference_structures.csv").set_index(
            "assay_id").loc[a, "wt_seq"]
        assert all(wt[p - 1] == w for p, w in zip(st.position, st.wt)), "site file / WT mismatch"
        res["c3"] = position_test(f, data, st.position[st.glcn6p_contact].to_numpy() - 1)
    if res["rna_type"] == "tRNA":
        res["anticodon"] = position_test(f, data, np.array(anticodon(ref_db)))
    return res


# ---------------------------------------------------------------- statistics over assays
def summarise(v: pd.Series, groups: pd.Series, seed=SEED) -> dict:
    v = v.dropna()
    g = groups.loc[v.index]
    rng = np.random.default_rng(seed)
    ab = [np.median(rng.choice(v.to_numpy(), len(v))) for _ in range(B)]
    ug = g.unique()
    cb = []
    for _ in range(B):
        pick = rng.choice(ug, len(ug))
        cb.append(np.median(np.concatenate([v[g == u].to_numpy() for u in pick])))
    w = wilcoxon(v).pvalue if (v != 0).sum() >= 1 else np.nan
    return dict(median=float(v.median()), n=int(len(v)), wins=int((v > 0).sum()),
                ci_assay=[float(x) for x in np.quantile(ab, [0.025, 0.975])],
                ci_group=[float(x) for x in np.quantile(cb, [0.025, 0.975])],
                wilcoxon_p=float(w), passes=bool(np.quantile(cb, 0.025) > 0))


def g1_table(split: str) -> pd.DataFrame:
    tag = "" if split == "dev" else f"_{split}"
    plug = pd.read_csv(ROOT / f"results/spikeslab_summary{tag}.csv").set_index("assay")
    integ = pd.read_csv(ROOT / f"results/spikeslab_summary{tag}_integrate.csv").set_index("assay")
    T = pd.DataFrame(index=integ.index)
    for name, S in [("integrate", integ), ("plugin", plug)]:
        T[f"g1_{name}"] = S.lpd_position_full - S.lpd_position_site_only
        T[f"c1_{name}"] = S.lpd_position_full - np.maximum(S.lpd_position_ensemble_only,
                                                          S.lpd_position_site_only)
        T[f"vs_ens_{name}"] = S.lpd_position_full - S.lpd_position_ensemble_only
    T["g1_variant"] = plug.lpd_variant_full - plug.lpd_variant_site_only
    T["c1_variant"] = plug.lpd_variant_full - np.maximum(plug.lpd_variant_ensemble_only,
                                                        plug.lpd_variant_site_only)
    T["fold_share"] = plug.additive_fold_share
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "held-out"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--one-shot", action="store_true",
                    help="required for held-out: PREREG Amendment 3, evaluated exactly once")
    a = ap.parse_args()
    out_json = ROOT / f"results/aim23_{a.split}.json"
    if a.split == "held-out":
        if not a.one_shot:
            raise SystemExit("held-out is evaluated once under Amendment 3: pass --one-shot")
        if out_json.exists():
            raise SystemExit(f"{out_json} exists: the held-out Aim 2/3 run has already happened")
    reg = registry()
    assays = reg.index[reg.split == a.split].tolist()
    with Pool(min(a.workers, len(assays))) as pool:
        res = pool.map(run_assay, assays)
    groups = reg.family_group

    G = g1_table(a.split)
    report = {"split": a.split, "score": SCORE, "per_assay": res}
    print(f"=== Aim 2, position-level CV, {a.split} ({len(G)} assays) ===")
    for col in ["g1_integrate", "g1_plugin", "c1_integrate", "c1_plugin", "vs_ens_integrate",
                "g1_variant", "c1_variant"]:
        s = summarise(G[col], groups)
        report[col] = s
        print(f"  {col:17s} median {s['median']:+.4f}  assay CI [{s['ci_assay'][0]:+.4f}, "
              f"{s['ci_assay'][1]:+.4f}]  group CI [{s['ci_group'][0]:+.4f}, {s['ci_group'][1]:+.4f}]"
              f"  wins {s['wins']}/{s['n']}  Wilcoxon p {s['wilcoxon_p']:.4f}  "
              f"{'PASS' if s['passes'] else 'fail'}")
    print(f"  fold share (additive fit), median {G.fold_share.median():.3f}  (a lower bound)")
    G.to_csv(ROOT / f"results/aim23_{a.split}_g1.csv")

    gt = pd.DataFrame([dict(assay=r["assay"], **r["gate"]) for r in res])
    gt.to_csv(ROOT / f"results/aim23_{a.split}_gate.csv", index=False)
    print(f"\n=== identifiability gate: {int(gt.gate_pass.sum())}/{len(gt)} pass (AUROC of q >= 0.8) ===")
    print(gt[["assay", "pi_sim", "pi_hat", "auroc_q", "auroc_abs_qbeta", "gate_pass"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))

    C = pd.DataFrame([dict(assay=r["assay"], **r["c2"]) for r in res if "c2" in r])
    report["c2"] = {}
    if len(C):
        C.to_csv(ROOT / f"results/aim23_{a.split}_c2.csv", index=False)
        n = len(C)
        pos = int((C.rho_model > 0).sum())
        beats = int((C.rho_model > C.rho_evo2).sum())
        med = float(C.rescue_auroc_model.median())
        need = int(np.ceil(2 * n / 3))
        report["c2"] = dict(n_assays=n, rho_positive=pos, beats_evo2=beats,
                            median_rescue_auroc=med, needed=need,
                            passes=bool(pos >= need and beats >= need and med > 0.6))
        print(f"\n=== C2: doubles and rescue ({n} assays with >= 30 singles and >= 1000 doubles) ===")
        print(C[["assay", "alpha_singles", "n_doubles", "rho_model", "rho_evo2", "n_rescue",
                 "n_rescue_restoring", "rescue_auroc_model", "rescue_auroc_evo2",
                 "rescue_auroc_model_restoring", "rescue_auroc_model_distal"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"  eps Spearman > 0: {pos}/{n}; > Evo 2: {beats}/{n} (need {need}); median rescue "
              f"AUROC {med:.3f} (need > 0.6), Evo 2 {C.rescue_auroc_evo2.median():.3f}; distal "
              f"{C.rescue_auroc_model_distal.median():.3f}  -> {'PASS' if report['c2']['passes'] else 'fail'}")

    for r in res:
        for k in ("c3", "anticodon"):
            if k in r:
                report[f"{k}_{r['assay']}"] = r[k]
                print(f"\n=== {k} on {r['assay']} ===  " + "  ".join(
                    f"{kk} {vv:.4g}" if isinstance(vv, float) else f"{kk} {vv}" for kk, vv in r[k].items()))
    out_json.write_text(json.dumps(report, indent=1, default=float))
    print(f"\n-> {out_json}")


if __name__ == "__main__":
    main()
