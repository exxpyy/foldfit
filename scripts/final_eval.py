#!/usr/bin/env python3
"""The pre-registered evaluation (PREREG.md Amendment 1, section F).

Primary score      bhatt, the reference-free ensemble Bhattacharyya coefficient (no free
                   parameters, no reference structure)
Primary metric     signed Spearman per assay, as the RNAGym leaderboard computes it
Co-primary metric  the same, partialling out the number of substitutions
Primary test       bhatt beats both stability-only baselines (S1, S4), and its partial Spearman
                   given Evo 2 is positive, each with a bootstrap-over-assays-within-type 95% CI
                   excluding zero
Reported with it   per-family effect sizes with CIs, the macro over type means (with the caveat
                   that one aptamer carries a third of it), and a paired per-assay Wilcoxon
                   alongside every bootstrap; where the two disagree, the per-assay test is the
                   conservative one

Usage:
  python scripts/final_eval.py --split dev            # sanity check, exploratory
  python scripts/final_eval.py --split held-out       # THE ONE-SHOT TEST
  python scripts/final_eval.py --split all            # leaderboard-comparable, parameter-free
                                                      # scores only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["Ribozyme", "tRNA", "Aptamer"]

PRIMARY = "bhatt"
SECONDARY = ["soft_0.5", "soft_1.0", "soft_2.0", "overlap", "S3"]
STABILITY = ["S1", "S4"]
EVO = ["cm"]
# RNA-FM and RiNALMo excluded: our cached scores predate RNAGym's v0.1.1 rescoring and do not
# reproduce the published values (see results/log.md section 4).
LMS = ["lm_evo2", "lm_RNAErnie", "lm_NT", "lm_evo1.5", "lm_evo1", "lm_GenSLM"]
ALL = [PRIMARY] + SECONDARY + STABILITY + EVO + LMS

SEED = 562
B = 5000


def partial_spearman(x, y, z) -> float:
    """Spearman(x, y) controlling for z, by residualising ranks."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 10:
        return np.nan
    X, Y, Z = (stats.rankdata(v[ok]) for v in (x, y, z))
    if len(np.unique(Z)) < 2:
        return stats.spearmanr(X, Y).correlation
    A = np.c_[np.ones(len(Z)), Z]
    rx = X - A @ np.linalg.lstsq(A, X, rcond=None)[0]
    ry = Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]
    return stats.spearmanr(rx, ry).correlation


def per_assay(split: str) -> pd.DataFrame:
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv")
    if split != "all":
        reg = reg[reg.split == split]
    rows = []
    for _, r in reg.iterrows():
        p = ROOT / f"data/processed/scores/{r.assay_id}.parquet"
        if not p.exists():
            print(f"  missing scores: {r.assay_id}")
            continue
        d = pd.read_parquet(p)
        cm = ROOT / f"data/processed/cm_scores/{r.assay_id}.parquet"
        if cm.exists():
            d = d.merge(pd.read_parquet(cm), on="mutant", how="left")
        d = d.replace([np.inf, -np.inf], np.nan)
        y = d["y"].to_numpy(float)
        cnt = -d["n_mut"].to_numpy(float)
        row = {"assay_id": r.assay_id, "rna_type": r.rna_type,
               "family_group": r.family_group, "split": r.split, "n": len(d)}
        for s in ALL:
            if s not in d.columns:
                row[s], row[s + "__p"] = np.nan, np.nan
                continue
            v = d[s].to_numpy(float)
            if np.isfinite(v).sum() < 10:
                row[s], row[s + "__p"] = np.nan, np.nan
                continue
            row[s] = stats.spearmanr(v, y, nan_policy="omit").correlation
            row[s + "__p"] = partial_spearman(v, y, cnt)
        # partial Spearman of the primary score given Evo 2, the proposal's comparator
        if "lm_evo2" in d.columns and PRIMARY in d.columns:
            row["primary_given_evo2"] = partial_spearman(
                d[PRIMARY].to_numpy(float), y, d["lm_evo2"].to_numpy(float))
        rows.append(row)
    return pd.DataFrame(rows)


def macro(df: pd.DataFrame, col: str) -> float:
    tm = [df[df.rna_type == t][col].mean() for t in TYPES]
    tm = [v for v in tm if pd.notna(v)]
    return float(np.mean(tm)) if tm else np.nan


def boot_diff(df: pd.DataFrame, c1: str, c2: str, rng) -> tuple[float, tuple, float]:
    """Bootstrap the macro difference, resampling assays within RNA type."""
    obs = macro(df, c1) - macro(df, c2)
    ds = []
    for _ in range(B):
        parts = [df[df.rna_type == t].iloc[rng.integers(0, n, n)]
                 for t in TYPES if (n := (df.rna_type == t).sum()) > 0]
        b = pd.concat(parts)
        ds.append(macro(b, c1) - macro(b, c2))
    ds = np.array(ds, float)
    return obs, tuple(np.nanpercentile(ds, [2.5, 97.5])), float(np.nanmean(ds > 0))


def boot_one(df: pd.DataFrame, c: str, rng) -> tuple[float, tuple]:
    obs = macro(df, c)
    ds = []
    for _ in range(B):
        parts = [df[df.rna_type == t].iloc[rng.integers(0, n, n)]
                 for t in TYPES if (n := (df.rna_type == t).sum()) > 0]
        ds.append(macro(pd.concat(parts), c))
    return obs, tuple(np.nanpercentile(np.array(ds, float), [2.5, 97.5]))


def cluster_indices(df: pd.DataFrame, rng, n_boot: int = B) -> list:
    """Row indices for `n_boot` bootstrap draws that resample whole FAMILY GROUPS.

    PREREG Amendment 2 (H-bis). The pre-registered bootstrap resamples assays independently within
    RNA type, which treats the six HDV-like held-out ribozymes as six independent observations.
    They share a fold, so that interval is anti-conservative. Here the unit of resampling is the
    family group: we draw G groups with replacement from the G groups present and take every assay
    inside each drawn group. The same draws are reused for every comparison, so differences between
    scores are paired across the bootstrap.
    """
    groups = [np.flatnonzero((df.family_group == g).to_numpy())
              for g in df.family_group.unique()]
    G = len(groups)
    return [np.concatenate([groups[i] for i in rng.integers(0, G, G)]) for _ in range(n_boot)]


def macro_idx(types: np.ndarray, v: np.ndarray, idx: np.ndarray) -> float:
    """The leaderboard macro (mean of the RNA-type means present) on a set of row indices."""
    tm = []
    for t in TYPES:
        m = v[idx][types[idx] == t]
        m = m[np.isfinite(m)]
        if m.size:
            tm.append(m.mean())
    return float(np.mean(tm)) if tm else np.nan


def mean_idx(v: np.ndarray, idx: np.ndarray) -> float:
    m = v[idx]
    m = m[np.isfinite(m)]
    return float(m.mean()) if m.size else np.nan


def boot_cluster(df, c1, c2, cidx, stat="macro") -> tuple[float, tuple, float]:
    """Cluster-bootstrap the difference c1 - c2. stat='macro' or 'mean' (plain mean of assays)."""
    types = df.rna_type.to_numpy()
    v1, v2 = df[c1].to_numpy(float), df[c2].to_numpy(float)
    f = (lambda v, i: macro_idx(types, v, i)) if stat == "macro" else (lambda v, i: mean_idx(v, i))
    allidx = np.arange(len(df))
    obs = f(v1, allidx) - f(v2, allidx)
    ds = np.array([f(v1, i) - f(v2, i) for i in cidx], float)
    return obs, tuple(np.nanpercentile(ds, [2.5, 97.5])), float(np.nanmean(ds > 0))


def boot_cluster_one(df, c, cidx, stat="macro") -> tuple[float, tuple]:
    types = df.rna_type.to_numpy()
    v = df[c].to_numpy(float)
    f = (lambda x, i: macro_idx(types, x, i)) if stat == "macro" else (lambda x, i: mean_idx(x, i))
    obs = f(v, np.arange(len(df)))
    ds = np.array([f(v, i) for i in cidx], float)
    return obs, tuple(np.nanpercentile(ds, [2.5, 97.5]))


def wilcox(df, c1, c2) -> float:
    d = (df[c1] - df[c2]).dropna()
    if len(d) < 5 or (d == 0).all():
        return np.nan
    return stats.wilcoxon(d).pvalue


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "held-out", "all"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    if a.split == "held-out":
        print("=" * 74)
        print("ONE-SHOT HELD-OUT EVALUATION (PREREG Amendment 1). Results are final.")
        print("=" * 74)

    D = per_assay(a.split)
    if D.empty:
        print("no assays scored for this split")
        return
    CIDX = cluster_indices(D, np.random.default_rng(SEED + 1))
    print(f"\n{len(D)} assays "
          f"{D.rna_type.value_counts().reindex(TYPES).fillna(0).astype(int).to_dict()}, "
          f"{D.family_group.nunique()} family groups, {int(D.n.sum()):,} variants\n")

    # ---- leaderboard table -------------------------------------------------
    rows = []
    for s in ALL:
        if D[s].notna().sum() == 0:
            continue
        tm = {t: D[D.rna_type == t][s].mean() for t in TYPES}
        tmp = {t: D[D.rna_type == t][s + "__p"].mean() for t in TYPES}
        rows.append({"score": s, **tm, "macro": macro(D, s),
                     "macro_countctrl": macro(D, s + "__p"),
                     "n_assays": int(D[s].notna().sum())})
    T = pd.DataFrame(rows).sort_values("macro", ascending=False)
    pd.set_option("display.width", 220)
    print("=== RNAGym metric: signed Spearman, mean within type, macro over type means ===")
    print(T.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    # ---- pre-registered primary test ---------------------------------------
    print(f"\n=== PRIMARY TEST: {PRIMARY} vs stability-only baselines ===")
    print("  (two intervals per row: the pre-registered within-type bootstrap, then the "
          "family-group\n   cluster bootstrap of Amendment 2 H-bis, which is the one we "
          "interpret)")
    for base in STABILITY:
        o, ci, pg = boot_diff(D, PRIMARY, base, rng)
        oc, cic, pgc = boot_cluster(D, PRIMARY, base, CIDX)
        w = wilcox(D, PRIMARY, base)
        ok = "PASS" if cic[0] > 0 else "fail"
        print(f"  {PRIMARY} - {base}: {o:+.4f}  within-type [{ci[0]:+.4f},{ci[1]:+.4f}] "
              f"P={pg:.3f} | cluster [{cic[0]:+.4f},{cic[1]:+.4f}] P={pgc:.3f} | "
              f"wilcoxon p={w:.4f}   [{ok}]")

    if "primary_given_evo2" in D.columns and D.primary_given_evo2.notna().any():
        o, ci = boot_one(D, "primary_given_evo2", rng)
        oc, cic = boot_cluster_one(D, "primary_given_evo2", CIDX)
        pos = int((D.primary_given_evo2 > 0).sum())
        ok = "PASS" if cic[0] > 0 else "fail"
        print(f"\n  partial Spearman of {PRIMARY} given Evo 2: {o:+.4f}  "
              f"within-type [{ci[0]:+.4f},{ci[1]:+.4f}] | cluster [{cic[0]:+.4f},{cic[1]:+.4f}]  "
              f"positive in {pos}/{D.primary_given_evo2.notna().sum()} assays   [{ok}]")

    # ---- comparators --------------------------------------------------------
    print(f"\n=== {PRIMARY} vs each comparator (raw, then count-controlled) ===")
    for c in EVO + LMS:
        if D[c].notna().sum() < 3:
            continue
        o, ci, pg = boot_diff(D, PRIMARY, c, rng)
        oc, cic, _ = boot_cluster(D, PRIMARY, c, CIDX)
        op, cip, pgp = boot_diff(D, PRIMARY + "__p", c + "__p", rng)
        opc, cipc, _ = boot_cluster(D, PRIMARY + "__p", c + "__p", CIDX)
        print(f"  vs {c:12s} raw {o:+.4f} wi[{ci[0]:+.4f},{ci[1]:+.4f}] "
              f"cl[{cic[0]:+.4f},{cic[1]:+.4f}] w={wilcox(D, PRIMARY, c):.3f} | "
              f"ctrl {op:+.4f} wi[{cip[0]:+.4f},{cip[1]:+.4f}] "
              f"cl[{cipc[0]:+.4f},{cipc[1]:+.4f}] w={wilcox(D, PRIMARY + '__p', c + '__p'):.3f}")

    # ---- largest type alone, free of the macro's type weighting -------------
    rz = D[D.rna_type == "Ribozyme"]
    if len(rz) >= 5:
        rz_cidx = cluster_indices(rz, np.random.default_rng(SEED + 2))
        print(f"\n=== Ribozymes only ({len(rz)} assays, {rz.family_group.nunique()} family "
              f"groups): no type weighting, the largest and hardest category ===")
        if a.split == "held-out":
            print("  PREREG Amendment 2 G-bis: this is the held-out readout we interpret, because "
                  "the\n  split has no tRNA assay and so the macro above is a two-type average in "
                  "which one\n  417-variant aptamer carries half the figure.")
        rows = []
        for s_ in ALL:
            if rz[s_].notna().sum() < 3:
                continue
            rows.append({"score": s_, "mean_rho": rz[s_].mean(),
                         "mean_rho_countctrl": rz[s_ + "__p"].mean(),
                         "n": int(rz[s_].notna().sum())})
        print(pd.DataFrame(rows).sort_values("mean_rho", ascending=False)
              .to_string(index=False, float_format=lambda v: f"{v: .4f}"))
        for c in [x for x in STABILITY + EVO + LMS if rz[x].notna().sum() >= 5]:
            d = (rz[PRIMARY] - rz[c]).dropna()
            if len(d) >= 5:
                _, cic, pgc = boot_cluster(rz, PRIMARY, c, rz_cidx, stat="mean")
                print(f"  {PRIMARY} - {c:12s}: mean {d.mean():+.4f}  "
                      f"cluster CI [{cic[0]:+.4f},{cic[1]:+.4f}] P(>0)={pgc:.3f}  "
                      f"wins {int((d > 0).sum())}/{len(d)}  "
                      f"wilcoxon p={stats.wilcoxon(d).pvalue:.4f}")

    # ---- per family ---------------------------------------------------------
    print("\n=== per family group (secondary, PREREG F2) ===")
    g = D.groupby("family_group").agg(
        n_assays=("assay_id", "size"), rna_type=("rna_type", "first"),
        bhatt=(PRIMARY, "mean"), bhatt_ctrl=(PRIMARY + "__p", "mean"),
        evo2=("lm_evo2", "mean"), cm=("cm", "mean")).reset_index()
    print(g.to_string(index=False, float_format=lambda v: f"{v: .4f}"))

    print("\n=== per assay ===")
    cols = ["assay_id", "rna_type", "n", PRIMARY, PRIMARY + "__p", "cm",
            "lm_evo2", "S1", "S4"]
    print(D[[c for c in cols if c in D]].to_string(
        index=False, float_format=lambda v: f"{v: .4f}"))

    out = a.out or f"results/final_eval_{a.split}.csv"
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(ROOT / out, index=False)
    print(f"\n-> {out}")
    if a.split == "held-out":
        print("\nCaveat required by PREREG F3, as corrected by Amendment 2 G-bis: held-out has "
              "NO tRNA\nassay, so the macro is a mean of two type means and the single "
              "417-variant aptamer assay\ncarries HALF of it. The nine-ribozyme section is the "
              "readout we interpret.")


if __name__ == "__main__":
    main()
