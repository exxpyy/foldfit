"""Folding-ensemble scores via ViennaRNA (Turner 2004, 37 C by default; the folding temperature is
RNA.cvar.temperature, and every 1/RT below follows it through rt()).

For a sequence x and fixed reference structure s* (never modified per variant):
  log Z(x)              partition function over all secondary structures (fc.pf)
  log Z_con(x)          ... restricted to structures containing every reference pair
  S2 raw  = log Z_con - log Z         = log P(all reference pairs form)
  S3 raw  = 1 - ensemble_defect(s*)    = expected fraction of nucleotides in their reference state
  soft(g) = log Z_soft(g) - log Z      where Z_soft rewards each nucleotide agreeing with s* by g kcal/mol
          = log E_P[exp(g * A(s) / RT)],  A(s) = number of nucleotides of s agreeing with s*

Reference-free scores (no s* at all), comparing the variant ensemble with the WT ensemble:
  overlap(x) = (1/N) sum_i  P_x(state of i) . P_wt(state of i)
             = probability that a structure drawn from P_x and one drawn from P_wt put a
               uniformly chosen nucleotide in the same pairing state (marginal approximation)
  bhatt(x)   = (1/N) sum_i  sum_s sqrt(P_x(s) P_wt(s))     Bhattacharyya coefficient
These generalise S3: S3 is the overlap when P_wt is replaced by a point mass at s*. They need no
inferred reference structure, so they are defined even where the functional fold is unknown.

Scores used downstream are differences from WT, oriented so higher = predicted fitter.
"""
from __future__ import annotations

import math

import numpy as np
import RNA

from .structures import CANONICAL, db_to_pairs

RT = 0.0019872 * (37 + 273.15)  # kcal/mol at the default 37 C; use rt() in code


def rt() -> float:
    """RT (kcal/mol) at the temperature ViennaRNA is currently folding at."""
    return 0.0019872 * (RNA.cvar.temperature + 273.15)
GAMMAS = (0.5, 1.0, 2.0)


def _pf_log_z(fc) -> float:
    """log Z after rescaling Boltzmann factors around the (constrained) MFE for numerical stability."""
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    return -g / rt()


def pair_marginals(fc, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense symmetric base-pair probability matrix and per-nucleotide unpaired probability.

    fc.bpp() returns a 1-indexed (n+1)x(n+1) upper triangle; mirror it so that row i holds the
    full conditional distribution of nucleotide i over its possible partners. Requires fc.pf()
    to have been called already.
    """
    bpp = fc.bpp()
    P = np.zeros((n, n))
    for i in range(1, n + 1):
        row = bpp[i]
        for j in range(i + 1, n + 1):
            p = row[j]
            if p > 0.0:
                P[i - 1, j - 1] = P[j - 1, i - 1] = p
    unpaired = np.clip(1.0 - P.sum(axis=1), 0.0, 1.0)
    return P, unpaired


def ensemble_overlap(P: np.ndarray, unp: np.ndarray,
                     P_wt: np.ndarray, unp_wt: np.ndarray) -> tuple[float, float]:
    """Overlap and Bhattacharyya coefficient between two ensembles' per-nucleotide state marginals.

    Each nucleotide i has a categorical distribution over {paired with j} U {unpaired}. Summing
    P * P_wt over the full symmetric matrix counts each pair once per endpoint, matching the
    per-nucleotide convention of the ensemble defect.
    """
    n = len(unp)
    overlap = float((P * P_wt).sum() + (unp * unp_wt).sum()) / n
    bhatt = float(np.sqrt(P * P_wt).sum() + np.sqrt(unp * unp_wt).sum()) / n
    return overlap, bhatt


def raw_scores(seq: str, ref_db: str, gammas=GAMMAS, wt_marginals=None) -> dict:
    """Absolute (not WT-relative) ensemble quantities for one sequence.

    wt_marginals: optional (P_wt, unpaired_wt) from pair_marginals() on the WT sequence. When
    given, the reference-free overlap scores are computed as well.
    """
    pairs = db_to_pairs(ref_db)
    out = {}
    fc = RNA.fold_compound(seq)
    mfe_s, mfe_e = fc.mfe()
    fc.exp_params_rescale(mfe_e)
    _, g_ens = fc.pf()
    out["mfe"] = mfe_e
    out["g_ens"] = g_ens
    out["agree"] = 1.0 - fc.ensemble_defect(ref_db)
    out["p_ref_struct_log"] = math.log(max(fc.pr_structure(ref_db), 1e-300))
    log_z = -g_ens / rt()

    if wt_marginals is not None:
        P, unp = pair_marginals(fc, len(seq))
        ov, bh = ensemble_overlap(P, unp, wt_marginals[0], wt_marginals[1])
        out["overlap"] = ov
        out["bhatt"] = bh

    compatible = all((seq[i], seq[j]) in CANONICAL for i, j in pairs)
    out["compatible"] = compatible
    if compatible:
        fcc = RNA.fold_compound(seq)
        fcc.hc_add_from_db(ref_db, RNA.CONSTRAINT_DB_DEFAULT | RNA.CONSTRAINT_DB_ENFORCE_BP)
        out["log_p_ref_pairs"] = _pf_log_z(fcc) - log_z
    else:
        out["log_p_ref_pairs"] = -math.inf

    for g in gammas:
        out[f"soft_{g}"] = soft_score(seq, pairs, g, log_z)
    return out


def soft_score(seq: str, pairs, g: float, log_z: float) -> float:
    """log E_P[exp(g A(s)/RT)], computed in penalty form for numerical stability.

    Rewarding each agreeing nucleotide by g (energy -g A) overflows double precision for long RNAs
    (g N / RT > ~700). Equivalently, penalize each DISAGREEING nucleotide by g (energy +g (N - A)),
    which keeps every Boltzmann factor <= 1, then add back g N / RT:
      log Z_bonus = log Z_penalty + g N / RT.
    Disagreement: an s*-paired nucleotide left unpaired (unpaired penalty g), or any pair (i, j) that
    is not a reference pair (penalty g per endpoint, 2g total)."""
    import numpy as np

    n = len(seq)
    partner = np.full(n, -1)
    bp = np.full((n + 1, n + 1), 2.0 * g)
    for i, j in pairs:
        partner[i], partner[j] = j, i
        bp[i + 1, j + 1] = bp[j + 1, i + 1] = 0.0
    bp[0, :] = bp[:, 0] = 0.0
    up = [0.0] + [g if partner[i] >= 0 else 0.0 for i in range(n)]
    fcs = RNA.fold_compound(seq)
    fcs.sc_set_bp(bp.tolist(), RNA.OPTION_DEFAULT)
    fcs.sc_set_up(up, RNA.OPTION_DEFAULT)
    return _pf_log_z(fcs) - log_z + g * n / rt()


def relative_scores(raw: dict, wt_raw: dict) -> dict:
    """WT-relative scores, oriented so higher = predicted fitter (WT = 0 for every score)."""
    rel = {
        "S1": -(raw["g_ens"] - wt_raw["g_ens"]),
        "S2": raw["log_p_ref_pairs"] - wt_raw["log_p_ref_pairs"],
        "S3": raw["agree"] - wt_raw["agree"],
        "S4": -(raw["mfe"] - wt_raw["mfe"]),
        "S2_struct": raw["p_ref_struct_log"] - wt_raw["p_ref_struct_log"],
        "incompatible": not raw["compatible"],
    }
    # Reference-free: WT self-overlap is the baseline, so a variant whose ensemble is more
    # concentrated on the WT's modal structure than the WT itself scores above 0.
    for k in ("overlap", "bhatt"):
        if k in raw and k in wt_raw:
            rel[k] = raw[k] - wt_raw[k]
    for k in raw:
        if k.startswith("soft_"):
            rel[k] = raw[k] - wt_raw[k]
    return rel
