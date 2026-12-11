"""Loading RNAGym fitness assays, mutation parsing, WT reconstruction and published LM scores."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW = "data/raw/rnagym/fitness_prediction"
PRED = "data/raw/model_predictions/model_predictions"
PACKED_LM = "data/processed/lm_scores"  # scripts/pack_lm_scores.py
REGISTRY = "data/processed/assay_registry.csv"

# published zero-shot models in RNAGym's model_predictions.zip: file column -> short name
LM_COLUMNS = {"evo2": "evo2_7b_score", "evo1.5": "evo_1.5_8k_base_score", "evo1": "evo_1_131k_base_score",
              "RNAErnie": "Mutation_Scores", "RNA-FM": "RNA_FM_scores", "NT": "kmer_pseudo_LL",
              "GenSLM": "logit_scores", "rinalmo": "logit_scores"}


def registry() -> pd.DataFrame:
    return pd.read_csv(REGISTRY).set_index("assay_id")


def parse_mutant(m: str) -> list[tuple[str, int, str]]:
    """'G12A,U30C' -> [('G', 11, 'A'), ('U', 29, 'C')]; positions in RNAGym strings are 1-based."""
    out = []
    for t in str(m).split(","):
        t = t.strip().replace("T", "U")
        if t:
            out.append((t[0], int(t[1:-1]) - 1, t[-1]))
    return out


def apply_mutations(wt: str, muts) -> str:
    s = list(wt)
    for w, p, v in muts:
        assert s[p] == w, (p, w, s[p])
        s[p] = v
    return "".join(s)


def load_assay(assay: str) -> pd.DataFrame:
    """Variants with parsed mutations; checks that every variant reconstructs from the WT."""
    wt = pd.read_csv("data/processed/reference_structures.csv").set_index("assay_id").loc[assay, "wt_seq"]
    df =pq.ParquetFile(f"{RAW}/assays/{assay}.parquet").read().to_pandas()[["mutant", "dms_score", "sequence"]]
    df["y"] = pd.to_numeric(df.dms_score, errors="coerce")
    df["mutant"] = df.mutant.astype(str).str.strip().str.replace("T", "U")
    df["muts"] = df.mutant.map(parse_mutant)
    df["n_mut"] = df.muts.map(len)
    df["sequence"] = df.sequence.str.upper().str.replace("T", "U")
    rebuilt = df.muts.map(lambda m: apply_mutations(wt, m))
    assert (rebuilt == df.sequence).all(), f"WT reconstruction failed for {assay}"
    df = df[df.n_mut > 0].dropna(subset=["y"])
    df = df.drop_duplicates("mutant")
    return df.reset_index(drop=True), wt


def load_lm_scores(assay: str) -> pd.DataFrame:
    """Published per-variant LM scores (higher = more likely under the model), keyed by mutant string.

    Prefers the packed parquet written by scripts/pack_lm_scores.py, which holds exactly these
    numbers for our 31 assays in 31 MB rather than the 1.4 GB raw archive. Falls back to the raw
    CSVs when the packed file is absent, so behaviour is unchanged on a machine that has them.
    """
    packed = f"{PACKED_LM}/{assay}.parquet"
    if os.path.exists(packed):
        return pd.read_parquet(packed)
    out = None
    for name, col in LM_COLUMNS.items():
        f = f"{PRED}/{name}/{assay}.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, usecols=["mutant", col])
        d["mutant"] = d.mutant.astype(str).str.strip().str.replace("T", "U")
        d = d.drop_duplicates("mutant").rename(columns={col: f"lm_{name}"})
        out = d if out is None else out.merge(d, on="mutant", how="outer")
    return out
