"""A toy partition function, for teaching only — never used for any result.

Its one job is to check that the exterior-loop recursion shown in the talk is the recursion that
actually sums the ensemble. The energy model is deliberately crude (every base pair contributes
the same energy, minimum hairpin 3), because the recursion's CORRECTNESS does not depend on the
energy model: the same decomposition carries the Turner parameters in ViennaRNA.

    Q(i,j)  = Q(i,j-1)  +  sum_h  Q(i,h-1) * Qb(h,j)        j unpaired, or j pairs with some h
    Qb(h,j) = x * Q(h+1,j-1)      if (h,j) may pair and j-h-1 >= MIN_LOOP,   x = exp(-e_pair/RT)

Verified against brute-force enumeration of every nested structure (see tests/test_pf_toy.py).
Do not compare its numbers with ViennaRNA's: different energy model, different units.
"""
from __future__ import annotations
import itertools

MIN_LOOP = 3
CANONICAL = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}


def can_pair(a: str, b: str) -> bool:
    return (a, b) in CANONICAL


def partition(seq: str, x: float = 2.0) -> float:
    """Q(0, n-1) by the exterior-loop recursion. x is the Boltzmann weight of one base pair."""
    n = len(seq)
    Q = [[1.0] * (n + 1) for _ in range(n + 1)]      # Q[i][j] over seq[i..j]; empty = 1
    for span in range(1, n + 1):
        for i in range(0, n - span + 1):
            j = i + span - 1
            total = Q[i][j - 1] if j > i else 1.0     # j unpaired
            for h in range(i, j - MIN_LOOP):          # j pairs with h
                if not can_pair(seq[h], seq[j]):
                    continue
                left = Q[i][h - 1] if h > i else 1.0
                inner = Q[h + 1][j - 1] if j - 1 >= h + 1 else 1.0
                total += left * (x * inner)
            Q[i][j] = total
    return Q[0][n - 1]


def brute_force(seq: str, x: float = 2.0) -> float:
    """Sum x^(number of pairs) over every nested structure. Exponential; for n <= 14 only."""
    n = len(seq)
    sites = [(i, j) for i in range(n) for j in range(i + MIN_LOOP + 1, n)
             if can_pair(seq[i], seq[j])]

    def nested(pairs) -> bool:
        used = set()
        for i, j in pairs:
            if i in used or j in used:
                return False
            used |= {i, j}
        for (a, b), (c, d) in itertools.combinations(pairs, 2):
            if a < c < b < d or c < a < d < b:        # crossing = pseudoknot
                return False
        return True

    total = 0.0
    for r in range(len(sites) + 1):
        for combo in itertools.combinations(sites, r):
            if nested(combo):
                total += x ** r
    return total
