"""Approach 3 correctness: the analytic gradient E_soft[f] - E[f] matches finite differences, and
theta = 0 reproduces the Foundation soft score exactly (PROJECT.md, correctness checks)."""
from __future__ import annotations

import numpy as np
import pytest

from foldfit.models import energetics as en
from foldfit.physics import soft_score, _pf_log_z
from foldfit.structures import db_to_pairs
import RNA

SEQ = "GGGAAACUUCGGUUUCCCAGCGAUAGCUGAAGCUAUCGC"
REF = "(((((((....))))))).((((((((....))))))))"


def test_theta_zero_reproduces_foundation_soft_score():
    pairs = db_to_pairs(REF)
    fc = RNA.fold_compound(SEQ)
    log_z = _pf_log_z(fc)
    for g in (0.5, 1.0, 2.0):
        s, _ = en.score_and_grad(SEQ, pairs, np.zeros(en.K), g, need_grad=False)
        assert s == pytest.approx(soft_score(SEQ, pairs, g, log_z), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_gradient_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    pairs = db_to_pairs(REF)
    theta = en.on_grid(rng.normal(0, 0.3, en.K))   # soft constraints have 0.01 kcal/mol resolution
    gamma = 0.8
    _, g = en.score_and_grad(SEQ, pairs, theta, gamma)
    h = 0.03
    for k in range(en.K + 1):
        e = np.zeros(en.K + 1)
        e[k] = h
        sp, _ = en.score_and_grad(SEQ, pairs, theta + e[:en.K], gamma + e[en.K], need_grad=False)
        sm, _ = en.score_and_grad(SEQ, pairs, theta - e[:en.K], gamma - e[en.K], need_grad=False)
        fd = (sp - sm) / (2 * h)
        assert g[k] == pytest.approx(fd, rel=2e-2, abs=2e-2), (en.FEATURES + ["gamma"])[k]


def test_unpaired_feature_counts_every_loop_type():
    """d log Z / d theta_unp[b] = -E[#unpaired b]/RT must hold in hairpin, interior, multi and
    exterior loops alike; a soft constraint missing one loop type would break it."""
    seq = "AAGGGACUUCGGUCCAAGCGAACAAGCAAACGCUUAA"
    n = len(seq)
    maps = en.feature_maps(seq)
    def logz(theta):
        up = theta[:4] @ maps[0]
        bp = np.tensordot(theta[4:], maps[1], axes=1)
        return en._fold(seq, up, bp)
    th = np.zeros(en.K)
    _, P = logz(th)
    punp = 1 - P.sum(0) - P.sum(1)
    h = 0.03
    for b in range(4):
        e = np.zeros(en.K)
        e[b] = h
        fd = (logz(th + e)[0] - logz(th - e)[0]) / (2 * h)
        assert fd == pytest.approx(-(maps[0][b] @ punp) / en.rt(), rel=2e-2, abs=2e-2)
