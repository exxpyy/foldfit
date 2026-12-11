"""The exterior-loop recursion must sum exactly the set brute force enumerates."""
import pytest
from foldfit.pf_toy import partition, brute_force

SEQS = ["GGGAAACCC", "GCGCAAAAGCGC", "AUAUAUAUAUAU", "GGGGAAAACCCC",
        "ACGUACGUACGU", "GCAUGCAUGCAU", "AAAAAAAAAA", "GGGAAAUCCCAU"]


@pytest.mark.parametrize("seq", SEQS)
@pytest.mark.parametrize("x", [1.0, 2.0, 0.5])
def test_recursion_matches_brute_force(seq, x):
    assert partition(seq, x) == pytest.approx(brute_force(seq, x), rel=1e-12)


def test_counts_structures_when_x_is_one():
    """At x = 1 every structure has weight 1, so Q is the number of nested structures."""
    for seq in SEQS:
        assert partition(seq, 1.0) == pytest.approx(brute_force(seq, 1.0), rel=1e-12)


def test_unpairable_sequence_has_one_structure():
    assert partition("AAAAAAAAAA", 2.0) == pytest.approx(1.0)
