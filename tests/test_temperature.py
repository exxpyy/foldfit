"""Scores stay correct when the folding temperature changes (planned cluster work, item 2).

log Z is computed as -G_ensemble / RT, so RT must follow RNA.cvar.temperature. The check is
against brute force: enumerate every secondary structure with subopt and sum the Boltzmann
weights at the same temperature.
"""
import math

import pytest
import RNA

from foldfit.physics import RT, _pf_log_z, raw_scores, rt

SEQ = "GGGAAACCCAGCUUCGG"  # 17 nt: every structure can be enumerated


@pytest.fixture
def temperature():
    old = RNA.cvar.temperature

    def set_t(t):
        RNA.cvar.temperature = t

    yield set_t
    RNA.cvar.temperature = old


def brute_log_z(seq: str, t: float) -> float:
    fc = RNA.fold_compound(seq)
    kt = 0.0019872 * (t + 273.15)
    energies = [s.energy for s in fc.subopt(100000)]  # all structures within 1000 kcal/mol
    return math.log(sum(math.exp(-e / kt) for e in energies))


def test_rt_default_is_37():
    assert rt() == pytest.approx(RT)


@pytest.mark.parametrize("t", [25.0, 37.0, 42.0])
def test_log_z_matches_enumeration(temperature, t):
    """Away from 37 C, ViennaRNA rescales the energy tables. The partition function keeps the
    rescaled energies in floating point, but subopt rounds them to 0.01 kcal/mol, so the two
    log Z values differ by up to ~0.02 here (exact at 37 C). The tolerance of 0.03 is well below
    the error from dividing by RT at 37 C (0.06-0.16 for this sequence), which the second assert
    checks."""
    temperature(t)
    fc = RNA.fold_compound(SEQ)
    tol = 1e-3 if t == 37.0 else 0.03
    truth = brute_log_z(SEQ, t)
    assert _pf_log_z(fc) == pytest.approx(truth, abs=tol)
    if t != 37.0:
        _, g = fc.pf()
        assert abs(-g / RT - truth) > 2 * tol  # the 37 C constant would fail this test


def test_soft_slope_uses_current_temperature(temperature):
    """d/dg soft(g) at g = 0 is N * agreement / RT, at the temperature being folded at."""
    temperature(25.0)
    ref = "(((...)))........"
    h = 1e-2  # ViennaRNA soft constraints are integer dcal/mol, so g must be a multiple of 0.01
    raw = raw_scores(SEQ, ref, gammas=(h,))
    slope = raw[f"soft_{h}"] / h
    assert slope == pytest.approx(len(SEQ) * raw["agree"] / rt(), rel=2e-2)
    assert rt() != pytest.approx(RT)
