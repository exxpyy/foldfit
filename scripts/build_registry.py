"""Stage 0: assay registry and the development / held-out split (grouped by RNA family).

Split procedure (fixed before any score is computed; recorded in results/PREREG.md):
  1. Related RNAs share a family group (FAMILY_GROUPS). Groups never straddle the split.
  2. Shuffle groups with numpy seed 562. Walk the shuffled list, adding groups to HELD-OUT until it
     holds >= 9 of the 31 assays (~30%).
  3. Accept the first shuffle (seed 562, 563, ...) satisfying: tRNA and glmS groups on opposite sides
     (each side keeps one functional-site annotation set); one aptamer group on each side; held-out
     has 9-12 assays and >= 3 assays with >= 1000 double mutants.

Usage: python scripts/build_registry.py
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from foldfit.structures import find_family_files, read_hmm

RAW = "data/raw/rnagym/fitness_prediction"

FAMILY_GROUPS = {
    "tRNA": ["Domingo_2018_tRNA", "Guy_2014_tRNA", "Li_2016_tRNA"],
    "HDV-like (HDV, CPEB3, drz-agam)": ["Beck_2022_ribozyme", "Roberts_2023_cepeb3_ribozyme", "Zhang_2020_cpeb3_ribozyme",
                                        "Roberts_2023_HDV_ribozyme", "Kobori_2015_ribozyme_j12", "Kobori_2015_ribozyme_p4"],
    "twister / twister-sister": ["Roberts_2023_tw_ribozyme", "Kobori_2015_ribozyme_tw", "Kobori_2016_osa_ribozyme",
                                 "Zhang_2024_line1_mini_ribozyme", "Zhang_2024_line1_full_ribozyme", "Zhang_2024_OR4K15_ribozyme"],
    "hammerhead": ["Roberts_2023_hh_ribozyme"],
    "hairpin": ["Roberts_2023_hp_ribozyme"],
    "glmS": ["Andreasson_2020_ribozyme"],
    "group I intron": ["Peri_2022_ribozyme", "Soo_2021_ribozyme"],
    "pistol": ["Kobori_2018_ribozyme"],
    "class II ligase (in vitro)": ["Pitt_2010_ribozyme"],
    "aminoacylation Fam1 (in vitro)": ["Janzen_2022_fam1a1_ribozyme", "Janzen_2022_fam1b1_ribozyme"],
    "aminoacylation Fam2 (in vitro)": ["Janzen_2022_fam21_ribozyme", "Janzen_2022_fam22_ribozyme"],
    "aminoacylation Fam3 (in vitro)": ["Janzen_2022_fam31_ribozyme"],
    "TPR polymerase (in vitro)": ["McRae_2024_5tu_ribozyme", "McRae_2024_t1_ribozyme"],
    "GFP aptamer": ["Tome_2014_GFP_aptamer"],
    "NELF-E aptamer": ["Tome_2014_NELFE_aptamer"],
}
SITE_ANNOTATIONS = {  # functional-site annotation sets available for the Approach 4 enrichment test
    "Domingo_2018_tRNA": "anticodon (from Rfam-mapped cloverleaf)", "Guy_2014_tRNA": "anticodon (from Rfam-mapped cloverleaf)",
    "Li_2016_tRNA": "anticodon (from Rfam-mapped cloverleaf)", "Andreasson_2020_ribozyme": "GlcN6P/catalytic contacts (PDB 2Z75)",
}


def choose_split(reg: pd.DataFrame) -> tuple[set, int]:
    groups = list(FAMILY_GROUPS)
    n_double = reg.set_index("assay_id").n_double
    for seed in range(562, 10_000):
        order = np.random.default_rng(seed).permutation(len(groups))
        held, n = set(), 0
        for g in (groups[i] for i in order):
            if n >= 9:
                break
            held.add(g)
            n += len(FAMILY_GROUPS[g])
        held_assays = [a for g in held for a in FAMILY_GROUPS[g]]
        ok = (("tRNA" in held) != ("glmS" in held)
              and (("GFP aptamer" in held) != ("NELF-E aptamer" in held))
              and 9 <= n <= 12
              and (n_double[held_assays] >= 1000).sum() >= 3)
        if ok:
            return held, seed
    raise RuntimeError("no split satisfies the constraints")


def main():
    ref = pd.read_parquet(f"{RAW}/reference_sheet_final.parquet").set_index("dms_id")
    structs = pd.read_csv("data/processed/reference_structures.csv").set_index("assay_id")
    group_of = {a: g for g, assays in FAMILY_GROUPS.items() for a in assays}
    assert set(group_of) == set(structs.index)
    rows = []
    for a in structs.index:
        df = pq.ParquetFile(f"{RAW}/assays/{a}.parquet").read().to_pandas()
        nm = df.mutant.astype(str).str.strip().map(lambda m: len([t for t in m.split(",") if t.strip()]))
        files = find_family_files(a)
        depth = read_hmm(files[1])["leng"] and float(open(files[1]).read().split("EFFN")[1].split()[0]) if files else 0.0
        rows.append(dict(
            assay_id=a, rna_type=ref.loc[a, "rna_type"], rna_type_granular=ref.loc[a, "rna_type_granular"],
            length=int(structs.loc[a, "length"]), n_variants=len(df), n_single=int((nm == 1).sum()),
            n_double=int((nm == 2).sum()), n_multi=int((nm >= 2).sum()),
            measured_function=ref.loc[a, "assay_description"], ref_structure_source=structs.loc[a, "ref_structure_source"],
            ref_structure=structs.loc[a, "ref_structure"], rfam_family=structs.loc[a, "rfam_family"],
            alignment_depth=depth, has_site_annotations=SITE_ANNOTATIONS.get(a, ""), structured="y",
            family_group=group_of[a], notes=ref.loc[a, "notes"]))
    reg = pd.DataFrame(rows)
    held, seed = choose_split(reg)
    reg["split"] = np.where(reg.family_group.isin(held), "held-out", "dev")
    reg.to_csv("data/processed/assay_registry.csv", index=False)
    print(f"accepted seed {seed}; held-out groups: {sorted(held)}")
    print(reg.groupby("split").agg(n_assays=("assay_id", "size"), n_double=("n_double", "sum")))
    print(reg[["assay_id", "family_group", "split", "n_single", "n_double", "alignment_depth"]].sort_values(["split", "family_group"]).to_string(index=False))


if __name__ == "__main__":
    main()
