"""Site-independent evolutionary baseline: PSSM log-odds from the Rfam profile HMM shipped by RNAGym.

The HMM's match-state emission probabilities e_k(a) are a position-specific scoring matrix with
Dirichlet-mixture pseudocounts already applied by HMMER (and HMMER's own sequence weighting).
A variant's score is sum over its substitutions w -> v at WT position p (match state k = m(p)) of
    log e_k(v) - log e_k(w),
the log-likelihood ratio mutant vs WT under an independent-site model. Insert-state positions
(no match state) contribute 0.
"""
from __future__ import annotations

import numpy as np

from .structures import a2m_match_map, find_family_files, read_a2m, read_hmm

IDX = {"A": 0, "C": 1, "G": 2, "U": 3}


def wt_offset(seq: str, wt: str) -> int:
    """Where the WT starts inside the a2m's first (query) sequence, or -1.

    Two things stop a plain substring search. Some a2m files carry flanking sequence (Guy_2014 has
    a 27-nt leader; the Kobori constructs carry the 17-nt T7 leader UAAUACGACUCACUAUA). And some
    mask the library's randomized region with N, so those columns do not match the WT literally.
    N is HMMER's any-nucleotide character, so we match it as a wildcard; the match states at those
    columns are still well defined and still score substitutions.
    """
    off = seq.find(wt)
    if off >= 0:
        return off
    for off in range(len(seq) - len(wt) + 1):
        if all(c == w or c == "N" for c, w in zip(seq[off:off + len(wt)], wt)):
            return off
    return -1


class PSSM:
    def __init__(self, assay: str, wt: str):
        files = find_family_files(assay)
        if files is None:
            raise FileNotFoundError(assay)
        a2m_path, hmm_path = files
        hmm = read_hmm(hmm_path)
        seq, mstate = a2m_match_map(read_a2m(a2m_path))
        off = wt_offset(seq, wt)
        if off < 0:
            raise ValueError(f"WT not found in a2m for {assay}")
        self.state = mstate[off:off + len(wt)]
        self.logp = np.log(hmm["emis"])
        self.wt = wt
        self.depth = hmm.get("effn")

    def score(self, muts) -> float:
        s = 0.0
        for w, p, v in muts:  # p is 0-based
            k = self.state[p]
            if k is not None:
                s += self.logp[k, IDX[v]] - self.logp[k, IDX[w]]
        return s

    def conservation(self) -> np.ndarray:
        """Per-WT-position information content (bits) of the matched state; NaN at insert positions."""
        out = np.full(len(self.wt), np.nan)
        for p, k in enumerate(self.state):
            if k is not None:
                e = np.exp(self.logp[k])
                out[p] = 2 + (e * np.log2(e)).sum()
        return out
