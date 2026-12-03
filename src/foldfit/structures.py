"""Reference structures: Rfam consensus structure mapped onto each wild type, plus dot-bracket utilities.

The Rfam profile HMMs shipped with RNAGym (data/raw/fitness_MSAs) carry a consensus-structure (CS)
character for every match state, and each assay's .a2m file aligns its WT to those match states
(uppercase = match, lowercase = insert, '-' = match state deleted in the WT). Mapping the CS
through the a2m gives a WT-specific reference structure.
"""
from __future__ import annotations

import glob
import os
import shutil as _shutil

import numpy as np

MSA_DIR = "data/raw/fitness_MSAs/fitness_MSAs"
CANONICAL = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
OPEN, CLOSE = "(<[{", ")>]}"


def read_hmm(path: str) -> dict:
    """Parse a HMMER3 profile: match-state emission probabilities (K x 4, order ACGU) and CS chars."""
    with open(path) as f:
        lines = f.read().splitlines()
    leng = int(next(l.split()[1] for l in lines if l.startswith("LENG")))
    start = next(i for i, l in enumerate(lines) if l.startswith("HMM "))
    i = start + 2
    if lines[i].strip().startswith("COMPO"):
        i += 3
    emis, cs = [], []
    while not lines[i].startswith("//"):
        tok = lines[i].split()
        # match line: k e_A e_C e_G e_U MAP CONS RF MM CS
        emis.append([float(t) for t in tok[1:5]])
        cs.append(tok[9] if len(tok) > 9 else ".")
        i += 3
    emis = np.exp(-np.array(emis))  # HMMER stores -ln(p)
    assert emis.shape[0] == leng, (path, emis.shape, leng)
    return {"emis": emis / emis.sum(1, keepdims=True), "cs": "".join(cs), "leng": leng}


def read_a2m(path: str) -> str:
    with open(path) as f:
        return "".join(l.strip() for l in f if not l.startswith(">"))


def a2m_match_map(a2m: str) -> tuple[str, list]:
    """Return (WT sequence, list mapping each WT position to its match-state index or None)."""
    seq, mstate, k = [], [], 0
    for ch in a2m:
        if ch == "-":
            k += 1
        elif ch.isupper():
            seq.append(ch)
            mstate.append(k)
            k += 1
        elif ch.islower():
            seq.append(ch.upper())
            mstate.append(None)
        # '.' = insert-state gap, consumes nothing
    return "".join(seq).replace("T", "U"), mstate


def cs_pairs(cs: str) -> list[tuple[int, int]]:
    """Nested pairs from a consensus-structure string; pseudoknot letters (Aa, Bb, ...) are dropped."""
    stacks = {o: [] for o in OPEN}
    pairs = []
    for i, ch in enumerate(cs):
        if ch in OPEN:
            stacks[ch].append(i)
        elif ch in CLOSE:
            o = OPEN[CLOSE.index(ch)]
            if stacks[o]:
                pairs.append((stacks[o].pop(), i))
    return sorted(pairs)


def pairs_to_db(pairs, n: int) -> str:
    s = ["."] * n
    for i, j in pairs:
        s[i], s[j] = "(", ")"
    return "".join(s)


def db_to_pairs(db: str) -> list[tuple[int, int]]:
    st, pairs = [], []
    for i, ch in enumerate(db):
        if ch == "(":
            st.append(i)
        elif ch == ")":
            pairs.append((st.pop(), i))
    assert not st, "unbalanced dot-bracket"
    return sorted(pairs)


def find_family_files(assay: str):
    """Locate (a2m, hmm) for an assay; the HMM is the one whose length equals the a2m's match count."""
    a2ms = [p for p in glob.glob(f"{MSA_DIR}/*/*.a2m") if os.path.basename(p)[:-4].lower() == assay.lower()]
    if not a2ms:
        return None
    a2m_path = a2ms[0]
    a2m = read_a2m(a2m_path)
    n_match = sum(1 for c in a2m if c == "-" or c.isupper())
    for hmm_path in glob.glob(os.path.join(os.path.dirname(a2m_path), "*.hmm")):
        if read_hmm(hmm_path)["leng"] == n_match:
            return a2m_path, hmm_path
    raise ValueError(f"no HMM matching {n_match} match states for {assay}")


def rfam_reference(assay: str, wt: str):
    """Map the Rfam consensus structure onto the WT. Returns (dot-bracket, info) or None."""
    files = find_family_files(assay)
    if files is None:
        return None
    a2m_path, hmm_path = files
    hmm = read_hmm(hmm_path)
    seq, mstate = a2m_match_map(read_a2m(a2m_path))
    assert seq == wt, f"a2m WT differs from reference WT for {assay}"
    state_to_pos = {k: p for p, k in enumerate(mstate) if k is not None}
    raw = cs_pairs(hmm["cs"])
    kept, dropped_gap, dropped_noncanon, dropped_loop = [], 0, 0, 0
    for a, b in raw:
        if a not in state_to_pos or b not in state_to_pos:
            dropped_gap += 1
            continue
        i, j = state_to_pos[a], state_to_pos[b]
        if j - i < 4:
            dropped_loop += 1
        elif (wt[i], wt[j]) not in CANONICAL:
            dropped_noncanon += 1
        else:
            kept.append((i, j))
    info = dict(a2m=a2m_path, hmm=hmm_path, n_consensus_pairs=len(raw), n_pairs=len(kept),
                dropped_deleted=dropped_gap, dropped_noncanonical=dropped_noncanon, dropped_short_loop=dropped_loop)
    return pairs_to_db(kept, len(wt)), info


# Infernal binaries: whichever cmalign is on PATH (SCC: .infernal/bin via .venv/bin/activate),
# falling back to the laptop's project-local env.
INFERNAL_BIN = os.path.dirname(_shutil.which("cmalign") or ".conda-infernal/bin/cmalign")
CM_DIR = "data/raw/rfam_cms"


def cmalign_ss(cm_name: str, seq: str, workdir: str) -> list:
    """Align seq to an Rfam CM with cmalign; return per-residue SS_cons characters (len == len(seq))."""
    import subprocess

    os.makedirs(workdir, exist_ok=True)
    fa, sto = os.path.join(workdir, "in.fa"), os.path.join(workdir, "out.sto")
    with open(fa, "w") as f:
        f.write(f">q\n{seq}\n")
    subprocess.run([f"{INFERNAL_BIN}/cmalign", "--notrunc", "-o", sto, f"{CM_DIR}/{cm_name}.cm", fa],
                   check=True, capture_output=True)
    aln, ss = "", ""
    for line in open(sto):
        if line.startswith("q "):
            aln += line.split()[1]
        elif line.startswith("#=GC SS_cons"):
            ss += line.split()[2]
    assert len(aln) == len(ss)
    per_res = [c_ss for c_seq, c_ss in zip(aln, ss) if c_seq not in "-."]
    assert len(per_res) == len(seq), (len(per_res), len(seq))
    # insert columns carry '.' in SS_cons: unpaired in the consensus
    return per_res


def cm_reference(wt: str, cm_name: str, seq_from: int, seq_to: int, workdir: str):
    """Reference structure for a WT with an accepted Rfam hit covering wt[seq_from-1:seq_to] (1-based).

    Inside the hit: Rfam consensus pairs (canonical, nested) are enforced and the remaining covered
    positions are forced unpaired. Outside the hit: positions fold freely (constrained MFE)."""
    import RNA

    sub = wt[seq_from - 1:seq_to]
    ss = cmalign_ss(cm_name, sub, workdir)
    off = seq_from - 1
    raw = cs_pairs("".join(c if c in OPEN + CLOSE else "." for c in ss))
    pairs = [(i + off, j + off) for i, j in raw if j - i >= 4 and (sub[i], sub[j]) in CANONICAL]
    con = ["."] * len(wt)
    for p in range(off, seq_to):
        con[p] = "x"
    for i, j in pairs:
        con[i], con[j] = "(", ")"
    fc = RNA.fold_compound(wt)
    fc.hc_add_from_db("".join(con), RNA.CONSTRAINT_DB_DEFAULT | RNA.CONSTRAINT_DB_ENFORCE_BP)
    db, _ = fc.mfe()
    assert all(db[i] == "(" and db[j] == ")" for i, j in pairs)
    info = dict(n_consensus_pairs=len(raw), n_rfam_pairs=len(pairs), n_dropped=len(raw) - len(pairs))
    return db, info


def validate_reference(db: str, wt: str) -> None:
    """Balanced, same length as WT, only canonical/GU pairs, hairpins >= 3 nt."""
    assert len(db) == len(wt)
    for i, j in db_to_pairs(db):
        assert (wt[i], wt[j]) in CANONICAL, (i, j, wt[i], wt[j])
        assert j - i >= 4


def pair_f1(db_a: str, db_b: str) -> float:
    a, b = set(db_to_pairs(db_a)), set(db_to_pairs(db_b))
    if not a and not b:
        return 1.0
    tp = len(a & b)
    return 2 * tp / (len(a) + len(b)) if (a or b) else 0.0
