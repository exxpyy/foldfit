import math

import numpy as np
import pytest
import RNA

from foldfit.physics import RT, raw_scores, relative_scores
from foldfit.structures import db_to_pairs, validate_reference

# Roberts_2023_hh_ribozyme WT; tests use its MFE as a stand-in reference structure
WT = "ACCGGAUGUGCUUUCCGGUCUGAUGAGUCCGUGAGGACGAAACAG"


def _ref():
    fc = RNA.fold_compound(WT)
    return fc.mfe()[0]


def test_wt_scores_are_zero():
    ref = _ref()
    raw = raw_scores(WT, ref)
    rel = relative_scores(raw, raw)
    for k, v in rel.items():
        if k != "incompatible":
            assert v == 0.0, k


def test_enforce_bp_enforces_every_reference_pair():
    ref = _ref()
    fc = RNA.fold_compound(WT)
    fc.hc_add_from_db(ref, RNA.CONSTRAINT_DB_DEFAULT | RNA.CONSTRAINT_DB_ENFORCE_BP)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    bpp = np.array(fc.bpp())
    for i, j in db_to_pairs(ref):
        assert bpp[i + 1][j + 1] == pytest.approx(1.0, abs=1e-9)


def test_log_p_ref_pairs_is_a_log_probability():
    raw = raw_scores(WT, _ref())
    assert raw["log_p_ref_pairs"] <= 1e-12
    # P(all ref pairs) >= P(exact ref structure)
    assert raw["log_p_ref_pairs"] >= raw["p_ref_struct_log"] - 1e-9


def test_soft_score_slope_at_zero_is_expected_agreement():
    """d/dg log E[exp(g A / RT)] at g = 0 equals E[A] / RT = N (1 - ensemble defect) / RT.

    ViennaRNA stores soft-constraint energies as integers in dcal/mol, so g must be a multiple of
    0.01 kcal/mol; a central difference at +-0.01 cancels the second-order (variance) term."""
    ref = _ref()
    g = 0.01
    raw = raw_scores(WT, ref, gammas=(g, -g))
    slope = (raw[f"soft_{g}"] - raw[f"soft_{-g}"]) / (2 * g)
    assert slope == pytest.approx(len(WT) * raw["agree"] / RT, rel=1e-3)


def test_soft_score_large_gamma_approaches_reference_structure_probability():
    """As g grows, log E[exp(g A/RT)] - g N / RT -> log P(s = s*)."""
    ref = _ref()
    g = 6.0
    raw = raw_scores(WT, ref, gammas=(g,))
    assert raw[f"soft_{g}"] - g * len(WT) / RT == pytest.approx(raw["p_ref_struct_log"], abs=0.05)


def test_incompatible_variant_flagged():
    ref = _ref()
    i, j = db_to_pairs(ref)[0]
    seq = list(WT)
    seq[i] = {"A": "C", "U": "C", "G": "A", "C": "A"}[WT[i]]  # never pairs with WT[j] canonically here
    seq = "".join(seq)
    raw = raw_scores(seq, ref)
    from foldfit.structures import CANONICAL
    if (seq[i], seq[j]) not in CANONICAL:
        assert not raw["compatible"] and raw["log_p_ref_pairs"] == -math.inf
        assert math.isfinite(raw["soft_1.0"])


def test_reference_structures_valid():
    import pandas as pd
    d = pd.read_csv("data/processed/reference_structures.csv")
    for _, r in d.iterrows():
        validate_reference(r.ref_structure, r.wt_seq)


def test_soft_penalty_form_matches_bonus_form():
    """The implemented penalty form equals the direct bonus form (where the latter does not overflow)."""
    ref = _ref()
    pairs = db_to_pairs(ref)
    paired = {i for p in pairs for i in p}
    for g in (0.5, 2.0):
        fc = RNA.fold_compound(WT)
        for i in range(len(WT)):
            if i not in paired:
                fc.sc_add_up(i + 1, -g)
        for i, j in pairs:
            fc.sc_add_bp(i + 1, j + 1, -2 * g)
        _, m = fc.mfe(); fc.exp_params_rescale(m); _, gs = fc.pf()
        f0 = RNA.fold_compound(WT); _, m0 = f0.mfe(); f0.exp_params_rescale(m0); _, g0 = f0.pf()
        bonus = -gs / RT + g0 / RT
        assert raw_scores(WT, ref, gammas=(g,))[f"soft_{g}"] == pytest.approx(bonus, abs=1e-4)  # ViennaRNA returns float32 energies
