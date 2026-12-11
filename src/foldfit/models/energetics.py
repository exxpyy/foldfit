"""Approach 3: functional-ensemble energetics learned from mutational scans.

Generative model (APPROACHES.md, Approach 3):

    s ~ P_theta(s | x) = exp(-E_theta(s, x) / RT) / Z_theta(x)
    E_theta(s, x) = E_Turner2004(s, x) + sum_k theta_k f_k(s, x)

with K = 7 sequence-general features, each a count over the structure s:

    f_unp[b]   number of unpaired nucleotides of base b         b in A, C, G, U
    f_pair[t]  number of base pairs of type t                    t in AU, CG, GU (either orientation)

Every feature is expressible as a ViennaRNA soft constraint (an energy added per unpaired
nucleotide, or per base pair), so the partition function, base-pair probabilities and samples all
come from ViennaRNA's own dynamic programming with the corrections included. theta_k is in
kcal/mol; theta_k > 0 makes the counted element less favourable.

The functional state is scored with the soft functional-ensemble log-probability:

    score_{theta,gamma}(x) = log Z^soft(x) - log Z(x)
                           = log E_{P_theta}[ exp(gamma A(s) / RT) ],

where A(s) is the number of nucleotides of s that agree with the reference structure s*.
gamma (kcal/mol per agreeing nucleotide) is learned too. As in physics.soft_score, Z^soft is
computed in penalty form (each DISagreeing nucleotide costs gamma, D = N - A), and gamma N / RT is
added back, so no Boltzmann factor overflows.

Gradients come from the same identity as Baum-Welch expected counts. For any energy term
c * g(s), d log Z / dc = -E[g] / RT, so

    d score / d theta_k = -( E_soft[f_k] - E[f_k] ) / RT
    d score / d gamma   =  ( N - E_soft[D] ) / RT  =  E_soft[A] / RT

and both expectations are linear in the base-pair probabilities (posterior marginals, the
forward-backward analogue): E[f_unp[b]] = sum over i with x_i = b of P(i unpaired),
E[f_pair[t]] = sum over i < j of type t of P(i.j), E_soft[D] = sum over reference-paired i of
P_soft(i unpaired) + 2 sum over non-reference pairs of P_soft(i.j).
"""
from __future__ import annotations

import numpy as np
import RNA

from ..physics import rt

BASES = "ACGU"
PAIR_TYPES = {"AU": {("A", "U"), ("U", "A")}, "CG": {("C", "G"), ("G", "C")},
              "GU": {("G", "U"), ("U", "G")}}
FEATURES = [f"unp_{b}" for b in BASES] + [f"pair_{t}" for t in PAIR_TYPES]
K = len(FEATURES)
GRID = 0.01  # kcal/mol: ViennaRNA's soft-constraint resolution


def on_grid(v):
    return np.round(np.asarray(v, float) / GRID) * GRID


def feature_maps(seq: str):
    """Per-position unpaired indicators (4, n) and pair-type masks (3, n, n), upper triangle."""
    n = len(seq)
    s = np.array(list(seq))
    unp = np.stack([(s == b).astype(float) for b in BASES])
    iu = np.triu(np.ones((n, n), bool), 1)
    pair = np.stack([np.array([[(s[i], s[j]) in tset for j in range(n)] for i in range(n)]) & iu
                     for tset in PAIR_TYPES.values()]).astype(float)
    return unp, pair


def _bpp_upper(fc, n: int) -> np.ndarray:
    P = np.array(fc.bpp())[1:n + 1, 1:n + 1]
    return np.triu(P, 1)


def _fold(seq: str, up: np.ndarray, bp: np.ndarray, need_bpp: bool = True):
    """log Z and the upper-triangular base-pair probabilities under soft constraints (kcal/mol)."""
    n = len(seq)
    fc = RNA.fold_compound(seq)
    fc.sc_set_up([0.0] + up.tolist(), RNA.OPTION_DEFAULT)
    full = np.zeros((n + 1, n + 1))
    full[1:, 1:] = bp + bp.T
    fc.sc_set_bp(full.tolist(), RNA.OPTION_DEFAULT)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, g = fc.pf()
    return -g / rt(), (_bpp_upper(fc, n) if need_bpp else None)


def score_and_grad(seq: str, ref_pairs, theta: np.ndarray, gamma: float, maps=None,
                   need_grad: bool = True):
    """score_{theta,gamma}(x) and its gradient with respect to (theta_1..theta_K, gamma)."""
    n = len(seq)
    theta, gamma = on_grid(theta), float(on_grid(gamma))
    unp_m, pair_m = maps if maps is not None else feature_maps(seq)
    up_theta = theta[:4] @ unp_m                                   # (n,)
    bp_theta = np.tensordot(theta[4:], pair_m, axes=1)             # (n, n) upper
    ref_paired = np.zeros(n)
    is_ref = np.zeros((n, n), bool)
    for i, j in ref_pairs:
        i, j = min(i, j), max(i, j)
        ref_paired[i] = ref_paired[j] = 1.0
        is_ref[i, j] = True
    iu = np.triu(np.ones((n, n), bool), 1)
    pen_bp = np.where(is_ref, 0.0, 2.0 * gamma) * iu
    logz, P = _fold(seq, up_theta, bp_theta, need_grad)
    logzs, Ps = _fold(seq, up_theta + gamma * ref_paired, bp_theta + pen_bp, need_grad)
    score = logzs - logz + gamma * n / rt()
    if not need_grad:
        return score, None
    punp = 1.0 - P.sum(0) - P.sum(1)
    punps = 1.0 - Ps.sum(0) - Ps.sum(1)
    ef = np.r_[unp_m @ punp, (pair_m * P).sum((1, 2))]
    efs = np.r_[unp_m @ punps, (pair_m * Ps).sum((1, 2))]
    e_d = (ref_paired * punps).sum() + 2.0 * (Ps * ~is_ref * iu).sum()
    grad = np.r_[-(efs - ef) / rt(), (n - e_d) / rt()]
    return score, grad
