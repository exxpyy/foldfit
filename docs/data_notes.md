# Data notes (Stage 0 audit, 2026-10-25)

## Sources

| What | Where | Local path |
|---|---|---|
| Fitness assays (70) + reference sheet | HF `Marks-lab/RNAgym`, `fitness_prediction/` | `data/raw/rnagym/` |
| Published zero-shot predictions (8 models) | marks.hms.harvard.edu `model_predictions.zip` (Dec 2025) | `data/raw/model_predictions/` |
| Profile HMMs + WT `.a2m` (12 assays, 9 Rfam families) | `fitness_MSAs.zip` | `data/raw/fitness_MSAs/` |
| PDB 1EHZ, 2Z75, 1O15 | `fitness_assays_3D_structures.zip` | `data/raw/fitness_assays_3D_structures/` |
| 20 candidate Rfam CMs | rfam.org/family/<name>/cm | `data/raw/rfam_cms/` |

Model predictions were kept only for the 31 structured assays. The 312 mRNA-assay files were deleted for disk space; re-download to restore them.

## Schema

- `reference_sheet_final.parquet` has 70 rows and the columns `dms_id, title, author, year, rna_type, rna_type_granular, raw_construct_seq, assay_description, pdb_structure, rfam_link, wt_dms_score, notes`. All are strings. **There is no reference secondary structure**; see `scripts/build_references.py`.
- Each `assays/<id>.parquet` has the columns `mutant, dms_score, sequence`, all strings. Five files carry extra columns with empty names; pandas' default reader fails on them, so read with `pyarrow.parquet.ParquetFile(...).read()`. Two Zhang_2024 files order the columns `mutant, sequence, dms_score`.
- `mutant` is a comma-separated list of substitutions such as `G12A`. Positions are **1-based**, and every substitution's WT base matches `raw_construct_seq`. Every variant's `sequence` equals the WT with the substitutions applied (checked for all 31 assays, `scripts/audit_assays.py`). Andreasson_2020 has one row with an empty `mutant` (the WT).
- `dms_score` is a string; convert it with `pd.to_numeric`. Soo_2021 has 589 NaN rows. Score scales differ widely across assays: rates, enrichments, log ratios, Kd-derived values. RNAGym evaluates with signed Spearman, so we assume higher = fitter, as RNAGym does.
- Prediction CSVs carry `mutant, DMS_score|dms_score, sequence, <score column>`:
  - RNAErnie writes T instead of U in `mutant`; normalize it before joining.
  - The score columns are `evo2_7b_score` (Evo 2 **7B**), `evo_1.5_8k_base_score`, `evo_1_131k_base_score`, `Mutation_Scores` (RNAErnie), `RNA_FM_scores`, `kmer_pseudo_LL` (NT), and `logit_scores` (GenSLM and RiNALMo).
  - The zip predates the leaderboard's RNA-FM/RiNALMo rescoring and contains no Evo 2 40B, AIDO.RNA or RNAGenesis.
- `fitness_MSAs` ships only single-sequence `.a2m` files (the WT aligned to an Rfam profile HMM) plus the HMMs. RF00005 alone has a 954-sequence `.fa`. Effective HMM depth (EFFN) is 954 for tRNA and only 3–45 for the ribozyme families, so the PSSM baseline is meaningful only for tRNA. Guy_2014's `.a2m` includes a 27-nt leader that is absent from the construct.

## Structured assays (31)

- 26 ribozymes, 3 tRNAs, 2 aptamers. Lengths range from 45 to 425 nt.
- Library designs fall into three groups:
  - complete single + double scans: Roberts_2023 ×5, Beck_2022, Janzen_2022 ×5, Kobori_2016, Tome_2014 ×2;
  - random multi-mutant libraries: Zhang, McRae, Li, Guy, Andreasson;
  - small randomized-region libraries: Kobori_2015, Kobori_2018, Peri_2022, Soo_2021.
- Pitt_2010 is described as "hammerhead" in `assay_description`, but its granular type and title indicate the class II ligase. We use the ligase label.

## Reference structures

Rfam-based for 18 assays, WT MFE fallback for 13 (Janzen ×5, Pitt, Tome ×2, Zhang_2024 ×3, McRae ×2). Per-assay details, including cmscan E-values, hit coverage and the pair F1 against the MFE, are in `data/processed/reference_structures.csv`.

## tRNA anticodons (used by the T3 sanity check)

The rule is loop offsets 2–4 of the anticodon hairpin:
- Domingo_2018 and Li_2016 (tRNA-Arg): **CCU**, positions 33–35 (1-based);
- Guy_2014 (SUP4-o): **UUA**, positions 36–38. The anticodon loop carries the pre-tRNA intron.

## glmS functional-site annotation (held-out C3 test)

`scripts/glms_site_annotation.py` takes the residues within 4 Å of GlcN6P in PDB 2Z75 (*T. tengcongensis* glmS: chain A is the substrate strand, chain B the ribozyme) and maps them onto the Andreasson_2020 WT by local alignment.
- **Alignment:** 74% identity for chain A and 83% for chain B. 64 of 74 WT positions are mapped; position 25 is matched by both chains.
- **Contacts (1-based WT positions):** 7, 8, 33, 48, 49, 63, 64. At position 64 the WT has A where the PDB has G.
- **Output:** `data/processed/site_annotations_glmS.csv`. It was built from the structure alone, with no fitness data.
