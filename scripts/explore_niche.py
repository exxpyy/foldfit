"""EXPLORATORY (development only): better folding scores for RNAs without homologs (MFE-fallback references).

Zero-shot alternatives to the WT-MFE reference (no fitness labels used):
  S3_mfe       agreement with the WT MFE structure (current)
  S3_mea       agreement with the WT maximum-expected-accuracy structure
  S3_centroid  agreement with the WT centroid structure
  overlap      reference-free: expected agreement between a structure drawn from the WT ensemble and one drawn
               from the mutant ensemble, (1/N)[2 sum_{i<j} P_wt(ij) P_mut(ij) + sum_i U_wt(i) U_mut(i)]
Few-shot (singles only): sample candidate folds from the WT Boltzmann ensemble (stochastic traceback), keep the
most frequent, score every variant by agreement with each candidate, pick the candidate whose score best ranks
the SINGLE mutants, and evaluate it on the DOUBLE mutants, which played no part in the choice.

Usage: python scripts/explore_niche.py [--workers 10] [--max-doubles 3000] [--n-cand 30]
Writes: results/explore_niche_dev.csv
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
import RNA

from foldfit.data import registry
from foldfit.evaluate import spearman

SEED = 562


def bpp_unpaired(fc, n):
    P = np.array(fc.bpp())[1:n + 1, 1:n + 1]
    P = P + P.T
    return P, 1.0 - P.sum(1)


def score_seq(args):
    seq, refs, Pw, Uw = args
    n = len(seq)
    fc = RNA.fold_compound(seq)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    P, U = bpp_unpaired(fc, n)
    out = [1.0 - fc.ensemble_defect(s) for s in refs]
    overlap = ((Pw * P).sum() + (Uw * U).sum()) / n
    return out + [overlap]


def run_assay(a, workers, max_doubles, n_cand):
    reg = registry()
    wt = pd.read_csv("data/processed/reference_structures.csv").set_index("assay_id").loc[a, "wt_seq"]
    d = pd.read_parquet(f"data/processed/scores/{a}.parquet")
    d = d[(d.n_mut <= 2) & np.isfinite(d.y)]
    sgl, dbl = d[d.n_mut == 1], d[d.n_mut == 2]
    if len(dbl) > max_doubles:
        dbl = dbl.sample(max_doubles, random_state=SEED)
    d = pd.concat([sgl, dbl]).reset_index(drop=True)

    md = RNA.md()
    md.uniq_ML = 1
    fc = RNA.fold_compound(wt, md)
    mfe_s, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    Pw, Uw = bpp_unpaired(fc, len(wt))
    mea_s, _ = fc.MEA()
    cen_s, _ = fc.centroid()
    RNA.init_rand(SEED)
    samples = pd.Series(fc.pbacktrack(1000)).value_counts()
    cands = [s for s in samples.index[:n_cand]]
    refs = [mfe_s, mea_s, cen_s] + cands

    with Pool(workers) as pool:
        S = np.array(pool.map(score_seq, [(s, refs, Pw, Uw) for s in d.sequence], chunksize=32))
    W = np.array(score_seq((wt, refs, Pw, Uw)))
    S = S - W  # WT-relative
    is1, is2 = (d.n_mut == 1).to_numpy(), (d.n_mut == 2).to_numpy()
    y = d.y.to_numpy()
    res = dict(assay=a, L=len(wt), n_single=int(is1.sum()), n_double=int(is2.sum()),
               mfe_vs_mea_bpdist=RNA.bp_distance(mfe_s, mea_s), top_candidate_freq=float(samples.iloc[0] / 1000))
    names = ["S3_mfe", "S3_mea", "S3_centroid"]
    for k, nm in enumerate(names):
        res[f"{nm}_all"] = spearman(S[:, k], y)
        res[f"{nm}_doubles"] = spearman(S[is2, k], y[is2])
    res["overlap_all"] = spearman(S[:, -1], y)
    res["overlap_doubles"] = spearman(S[is2, -1], y[is2])
    cand = S[:, 3:-1]
    rho_single = np.array([spearman(cand[is1, k], y[is1]) for k in range(cand.shape[1])])
    best = int(np.nanargmax(rho_single))
    res["fewshot_best_single_rho"] = float(rho_single[best])
    res["fewshot_doubles"] = spearman(cand[is2, best], y[is2])
    res["fewshot_bpdist_to_mfe"] = RNA.bp_distance(cands[best], mfe_s)
    res["oracle_best_doubles"] = float(np.nanmax([spearman(cand[is2, k], y[is2]) for k in range(cand.shape[1])]))
    res["fewshot_structure"] = cands[best]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-doubles", type=int, default=3000)
    ap.add_argument("--n-cand", type=int, default=30)
    a = ap.parse_args()
    reg = registry()
    todo = reg.index[(reg.split == "dev") & reg.ref_structure_source.str.startswith("mfe_fallback")]
    rows = []
    for x in todo:
        rows.append(run_assay(x, a.workers, a.max_doubles, a.n_cand))
        print(x, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("results/explore_niche_dev.csv", index=False)
    cols = ["assay", "n_single", "n_double", "S3_mfe_all", "S3_mea_all", "S3_centroid_all", "overlap_all",
            "S3_mfe_doubles", "fewshot_doubles", "oracle_best_doubles", "fewshot_best_single_rho", "fewshot_bpdist_to_mfe"]
    print(R[cols].round(3).to_markdown(index=False))
    print("\nmedians:\n", R[cols[3:]].median().round(3).to_string())
    print("\nfew-shot beats MFE reference on doubles in", int((R.fewshot_doubles > R.S3_mfe_doubles).sum()), "/", len(R))


if __name__ == "__main__":
    main()
