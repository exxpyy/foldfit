"""Functional-site annotation for the held-out glmS assay: residues within 4 A of GlcN6P (GLP) in PDB 2Z75,
mapped onto the Andreasson_2020 WT by local alignment. Uses only the crystal structure (no fitness data).

Usage: python scripts/glms_site_annotation.py
Writes: data/processed/site_annotations_glmS.csv
"""
import numpy as np
import pandas as pd

PDB = "data/raw/fitness_assays_3D_structures/fitness_assays_3D_structures/2z75.pdb"
ASSAY = "Andreasson_2020_ribozyme"


def parse(path):
    res, lig = {}, []
    for l in open(path):
        if not l.startswith(("ATOM", "HETATM")):
            continue
        name, chain, resi = l[17:20].strip(), l[21], int(l[22:26])
        xyz = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        if name == "GLP":
            lig.append(xyz)
        elif l.startswith("ATOM") and name in "ACGU":
            res.setdefault((chain, resi), [name, []])[1].append(xyz)
    return res, np.array(lig)


def smith_waterman(a, b, match=2, mis=-1, gap=-2):
    H = np.zeros((len(a) + 1, len(b) + 1))
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            H[i, j] = max(0, H[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mis), H[i - 1, j] + gap, H[i, j - 1] + gap)
    i, j = np.unravel_index(H.argmax(), H.shape)
    pairs = []
    while i > 0 and j > 0 and H[i, j] > 0:
        if H[i, j] == H[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mis):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif H[i, j] == H[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return pairs[::-1], H.max()


def main():
    res, lig = parse(PDB)
    keys = sorted(res, key=lambda k: (k[0], k[1]))
    pdb_seq = "".join(res[k][0] for k in keys)
    contact = np.array([min(np.linalg.norm(np.array(res[k][1])[:, None] - lig[None], axis=2).min(), 99) <= 4.0 for k in keys])
    wt = pd.read_csv("data/processed/reference_structures.csv").set_index("assay_id").loc[ASSAY, "wt_seq"]
    out = []
    for chain in sorted({k[0] for k in keys}):
        idx = [n for n, k in enumerate(keys) if k[0] == chain]
        seq = "".join(pdb_seq[n] for n in idx)
        aln, score = smith_waterman(wt, seq)
        ident = np.mean([wt[i] == seq[j] for i, j in aln]) if aln else 0
        print(f"chain {chain}: {len(seq)} nt, local alignment {len(aln)} positions, identity {ident:.2f}, score {score:.0f}")
        for i, j in aln:
            k = keys[idx[j]]
            out.append(dict(position=i + 1, wt=wt[i], pdb_chain=chain, pdb_resi=k[1], pdb_base=seq[j], glcn6p_contact=bool(contact[idx[j]])))
    df = pd.DataFrame(out).sort_values("position")
    df.to_csv("data/processed/site_annotations_glmS.csv", index=False)
    print(f"mapped {df.position.nunique()}/{len(wt)} WT positions; GlcN6P contacts: {df[df.glcn6p_contact].position.tolist()}")
    print("all 2Z75 residues within 4 A of GlcN6P:", [f"{k[0]}{k[1]}{res[k][0]}" for k, c in zip(keys, contact) if c])


if __name__ == "__main__":
    main()
