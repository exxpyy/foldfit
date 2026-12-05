#!/usr/bin/env python3
"""Does the beyond-fold term find tertiary-contact nucleotides? (PREREG Amendment 18)

Aim 2's site-recovery result -- MechMix's beyond-fold labels single out the glmS ligand contacts
with no annotation in the fit -- rests on one assay, and §37 showed the tRNA anticodon cannot
extend it. Three other benchmark assays have solved structures and have never been used:
Guy_2014_tRNA (1EHZ), McRae_2024_5tu and McRae_2024_t1 (both 8T2P). All three are development
assays whose MechMix fits already exist, so nothing is refitted and no held-out budget is spent.

A construct position is a TERTIARY-CONTACT SITE if its residue has a heavy atom within 4.0 A of a
heavy atom of another residue that is neither sequence-adjacent nor its partner in the reference
secondary structure -- i.e. a contact the secondary-structure model does not already represent.

  python scripts/tertiary_sites.py
"""
from __future__ import annotations

import gzip
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/pdb"
CUTOFF = 3.5          # Amendment 19: base-base contacts only, tighter cutoff
BASE_ATOMS = {"N1","C2","N3","C4","C5","C6","N6","O6","N7","C8","N9","O2","N4","O4","N2"}
GATE = (0.05, 0.50)   # the annotation must mark 5-50% of positions to be interpretable
ASSAYS = {
    "Guy_2014_tRNA": "1EHZ",
    "McRae_2024_5tu_ribozyme": "8T2P",
    "McRae_2024_t1_ribozyme": "8T2P",
}
# modified residues map to the parent base so the structure sequence can be matched
PARENT = {"PSU": "U", "5MU": "U", "1MA": "A", "2MG": "G", "M2G": "G", "7MG": "G",
          "OMG": "G", "OMC": "C", "5MC": "C", "H2U": "U", "4SU": "U", "YG": "G",
          "1MG": "G", "G7M": "G", "UR3": "U", "A2M": "A", "MA6": "A", "6MZ": "A"}


def fetch(pdb_id: str) -> str:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{pdb_id}.cif"
    if not f.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.cif.gz"
        raw = urllib.request.urlopen(url, timeout=60).read()
        f.write_bytes(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    return f.read_text()


def parse_atoms(cif: str):
    """Heavy atoms of RNA residues, by (chain, residue id), using the mmCIF column header."""
    cols, rows, inloop = {}, [], False
    for line in io.StringIO(cif):
        if line.startswith("_atom_site."):
            cols[line.strip().split(".")[1]] = len(cols); inloop = True; continue
        if inloop and (line.startswith("ATOM") or line.startswith("HETATM")):
            p = line.split()
            if len(p) < len(cols):
                continue
            comp = p[cols["label_comp_id"]]
            base = comp if comp in "AUGC" and len(comp) == 1 else PARENT.get(comp)
            if base is None or p[cols["type_symbol"]] == "H":
                continue
            ch = p[cols["auth_asym_id"]] if "auth_asym_id" in cols else p[cols["label_asym_id"]]
            rid = p[cols["auth_seq_id"]] if "auth_seq_id" in cols else p[cols["label_seq_id"]]
            try:
                xyz = (float(p[cols["Cartn_x"]]), float(p[cols["Cartn_y"]]),
                       float(p[cols["Cartn_z"]]))
            except ValueError:
                continue
            atom = p[cols["label_atom_id"]].strip('"')
            rows.append((ch, int(rid), base, xyz, atom in BASE_ATOMS))
        elif inloop and line.startswith("#"):
            inloop = False
    return rows


def chain_residues(rows, chain):
    res = {}
    for ch, rid, base, xyz, is_base in rows:
        if ch != chain or not is_base:          # Amendment 19: base atoms only
            continue
        res.setdefault(rid, [base, []])[1].append(xyz)
    order = sorted(res)
    return order, "".join(res[r][0] for r in order), {r: np.array(res[r][1]) for r in order}


def db_partners(db: str) -> dict:
    st, out = [], {}
    for i, c in enumerate(db):
        if c == "(":
            st.append(i)
        elif c == ")" and st:
            j = st.pop(); out[i] = j; out[j] = i
    return out


def contacts(order, coords, partner_struct, offset):
    """Residues with a heavy atom within CUTOFF of a non-adjacent, non-base-paired residue."""
    hits = set()
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            if abs(a - b) <= 1:
                continue
            ca, cb = coords[a], coords[b]
            d = np.sqrt(((ca[:, None, :] - cb[None, :, :]) ** 2).sum(-1)).min()
            if d > CUTOFF:
                continue
            pa, pb = a - offset, b - offset           # construct coordinates
            if partner_struct.get(pa) == pb:
                continue                               # already a reference base pair
            hits.add(pa); hits.add(pb)
    return hits


def main():
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").set_index("assay_id")
    rows, per_assay = [], []
    for assay, pdb_id in ASSAYS.items():
        pos = pd.read_csv(ROOT / f"results/mechmix/{assay}_positions.csv")
        wt = "".join(pos.wt.astype(str))
        db = str(reg.loc[assay, "ref_structure"])
        partner = db_partners(db)
        atoms = parse_atoms(fetch(pdb_id))
        best = None
        for ch in sorted({c for c, *_ in atoms}):
            order, seq, coords = chain_residues(atoms, ch)
            if len(seq) < 20:
                continue
            k = wt.find(seq)                           # structure sequence inside the construct
            if k < 0:
                for trim in range(1, 6):               # tolerate unresolved termini
                    k = wt.find(seq[trim:-trim] if trim * 2 < len(seq) else seq)
                    if k >= 0:
                        order, coords = order[trim:len(order) - trim], coords
                        seq = seq[trim:-trim]
                        break
            if k >= 0 and (best is None or len(seq) > len(best[1])):
                best = (ch, seq, order, coords, order[0] - k)
        if best is None:
            print(f"  {assay:28s} {pdb_id}: no chain matched the construct -> DROPPED", flush=True)
            per_assay.append(dict(assay=assay, pdb=pdb_id, status="dropped: no sequence match"))
            continue
        ch, seq, order, coords, offset = best
        cov = len(seq) / len(wt)
        if cov < 0.5:
            print(f"  {assay:28s} {pdb_id} chain {ch}: covers {cov:.0%} -> DROPPED", flush=True)
            per_assay.append(dict(assay=assay, pdb=pdb_id, status=f"dropped: {cov:.0%} coverage"))
            continue
        site = contacts(order, coords, partner, offset)
        obs = pos[pos.observed.astype(str).str.lower().isin(["true", "1"])].copy()
        obs["tertiary"] = obs.position.sub(1).isin(site)
        rate = float(obs.tertiary.mean())
        if not (GATE[0] <= rate <= GATE[1]):     # Amendment 19 CN, checked before the test
            print(f"  {assay:28s} {pdb_id}: label marks {rate:.0%} of positions, outside "
                  f"{GATE[0]:.0%}-{GATE[1]:.0%} -> UNINFORMATIVE, excluded", flush=True)
            per_assay.append(dict(assay=assay, pdb=pdb_id, rate=rate,
                                  status=f"uninformative: {rate:.0%} labelled"))
            continue
        a = obs[obs.tertiary].q_site.to_numpy()
        b = obs[~obs.tertiary].q_site.to_numpy()
        if len(a) < 3 or len(b) < 3:
            print(f"  {assay:28s} too few positions ({len(a)} vs {len(b)}) -> DROPPED", flush=True)
            per_assay.append(dict(assay=assay, pdb=pdb_id, status="dropped: too few positions"))
            continue
        u = stats.mannwhitneyu(a, b, alternative="greater")
        auroc = u.statistic / (len(a) * len(b))
        print(f"  {assay:28s} {pdb_id} chain {ch}  cov {cov:.0%}  "
              f"contacts {len(a):3d} vs {len(b):3d}  p {u.pvalue:.4f}  AUROC {auroc:.2f}  "
              f"median {np.median(a):.2f} vs {np.median(b):.2f}", flush=True)
        per_assay.append(dict(assay=assay, pdb=pdb_id, chain=ch, coverage=cov,
                              n_contact=len(a), n_other=len(b), p=u.pvalue, auroc=auroc,
                              median_contact=float(np.median(a)),
                              median_other=float(np.median(b)), status="tested"))
        obs["assay"] = assay
        rows.append(obs[["assay", "position", "wt", "q_site", "paired_in_ref", "tertiary"]])

    P = pd.DataFrame(per_assay)
    P.to_csv(ROOT / "results/tertiary_sites.csv", index=False)
    if rows:
        A = pd.concat(rows, ignore_index=True)
        A.to_csv(ROOT / "results/tertiary_sites_positions.csv", index=False)
        pa = A[A.tertiary].q_site.to_numpy(); pb = A[~A.tertiary].q_site.to_numpy()
        u = stats.mannwhitneyu(pa, pb, alternative="greater")
        print(f"\n=== POOLED over {A.assay.nunique()} assays ===")
        print(f"  {len(pa)} tertiary-contact positions vs {len(pb)} others")
        print(f"  one-sided Mann-Whitney p = {u.pvalue:.4f}   "
              f"AUROC {u.statistic/(len(pa)*len(pb)):.2f}   "
              f"median {np.median(pa):.2f} vs {np.median(pb):.2f}")
        tested = P[P.status == "tested"]
        agree = int((tested.auroc > 0.5).sum())
        print(f"\n=== PREREG Amendment 18 CL ===")
        print(f"  pooled significant at 0.05: {u.pvalue < 0.05}")
        print(f"  assays pointing the same way: {agree} of {len(tested)}")
        print(f"  -> {'SUPPORTED' if (u.pvalue < 0.05 and agree >= 2) else 'REFUTED'}")
    print("-> results/tertiary_sites.csv")


if __name__ == "__main__":
    main()
