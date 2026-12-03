#!/usr/bin/env python3
"""Covariance-model (SCFG) log-odds score for every variant.

An Rfam covariance model is a stochastic context-free grammar over (sequence, secondary
structure): it gives P(x | family) marginalised over alignments, and Infernal reports the score
as bits against a null model, i.e. a log-likelihood ratio

    bit(x) = log2 P(x | CM) - log2 P(x | null).

We score a variant relative to the wild type, cm(x) = bit(x) - bit(wt), oriented so that higher
means predicted fitter, matching every other score in the project.

Why this is the right evolutionary comparator rather than a profile HMM. A CM scores base pairs
as pairs, so it carries covariation: a mutation that breaks a conserved pair is penalised, and
the compensating mutation on the partner is not. A profile HMM (our existing `pssm`) treats
positions independently and cannot see that. The CM is therefore the evolutionary model that
knows about structure, which makes "does the thermodynamic ensemble add anything beyond it" a
genuinely demanding question rather than a straw man.

It is also the same model class as the folding ensemble: both are SCFGs. The difference is where
the parameters come from, covariation across homologs versus nearest-neighbour thermodynamics.

Only the 18 assays with an Rfam family can be scored; the rest get NaN, and the combination
model treats a missing source as contributing its prior mean.

Writes data/processed/cm_scores/<assay>.parquet with columns (mutant, cm).

Usage:
  python scripts/cm_scores.py --split dev --cpu 4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CM_DIR = ROOT / "data/raw/rfam_cms"
OUT = ROOT / "data/processed/cm_scores"
def _find_cmalign() -> str:
    """Locate cmalign: $CMALIGN, then the bundled conda env, then PATH (e.g. an HPC module)."""
    import shutil
    env = os.environ.get("CMALIGN")
    if env:
        return env
    local = ROOT / ".conda-infernal/bin/cmalign"
    if local.exists():
        return str(local)
    found = shutil.which("cmalign")
    if found:
        return found
    raise FileNotFoundError(
        "cmalign not found. Install Infernal (conda install -c bioconda infernal), "
        "load the cluster module, or set CMALIGN=/path/to/cmalign")


CMALIGN = None  # resolved lazily so the import does not fail where Infernal is absent


def find_cm(family: str) -> Path | None:
    """Rfam family names in the registry differ from the CM filenames only by case."""
    if not family:
        return None
    for p in CM_DIR.glob("*.cm"):
        if p.stem.lower() == family.lower():
            return p
    return None


def run_cmalign(cm: Path, seqs: list[str], names: list[str], cpu: int) -> dict[str, float]:
    """Return {name: bit score}. Sequences that Infernal drops simply do not appear."""
    with tempfile.TemporaryDirectory() as td:
        fa = Path(td) / "in.fa"
        sfile = Path(td) / "scores.txt"
        with open(fa, "w") as fh:
            for n, s in zip(names, seqs):
                fh.write(f">{n}\n{s}\n")
        global CMALIGN
        if CMALIGN is None:
            CMALIGN = _find_cmalign()
        cmd = [str(CMALIGN), "--cpu", str(cpu), "--noprob", "--sfile", str(sfile),
               "-o", os.devnull, str(cm), str(fa)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if not sfile.exists():
            raise RuntimeError(f"cmalign produced no score file: {res.stderr[-400:]}")
        out = {}
        for line in sfile.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            f = line.split()
            # idx seq_name length cm_from cm_to trunc bit_sc ...
            if len(f) >= 7:
                try:
                    out[f[1]] = float(f[6])
                except ValueError:
                    pass
        return out


def score_assay(assay: str, family: str, cpu: int, chunk: int = 50000) -> pd.DataFrame | None:
    cm = find_cm(family)
    if cm is None:
        return None
    # Read variants from the raw assay, not from our score files: the CM score has nothing to
    # do with folding, so it should not wait on (or inherit the variant subset of) that run.
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from foldfit.data import load_assay
    d, wt = load_assay(assay)
    d = d[["mutant", "sequence"]].reset_index(drop=True)

    wt_bits = run_cmalign(cm, [wt], ["WT"], cpu).get("WT")
    if wt_bits is None:
        raise RuntimeError(f"{assay}: cmalign could not score the wild type")

    bits: dict[str, float] = {}
    names = [f"v{i}" for i in range(len(d))]
    for i in range(0, len(d), chunk):
        sl = slice(i, i + chunk)
        bits.update(run_cmalign(cm, d.sequence.iloc[sl].tolist(), names[sl], cpu))
    vals = [bits.get(n, float("nan")) for n in names]
    return pd.DataFrame({"mutant": d.mutant, "cm": [v - wt_bits for v in vals]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--assays", nargs="*")
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").fillna({"rfam_family": ""})
    if a.assays:
        reg = reg[reg.assay_id.isin(a.assays)]
    elif a.split != "all":
        reg = reg[reg.split == a.split]
    reg = reg[reg.rfam_family != ""]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(reg)} assays with an Rfam family\n")

    for _, r in reg.iterrows():
        assay, fam = r["assay_id"], r["rfam_family"]
        dest = OUT / f"{assay}.parquet"
        if dest.exists() and not a.overwrite:
            print(f"  skip {assay} (exists)")
            continue
        try:
            df = score_assay(assay, fam, a.cpu)
        except Exception as exc:
            print(f"  !! {assay} ({fam}): {exc}")
            continue
        if df is None:
            print(f"  -- {assay}: no CM for '{fam}' or no score file yet")
            continue
        df.to_parquet(dest, index=False)
        ok = df.cm.notna().sum()
        print(f"  {assay:32s} {fam:16s} {ok}/{len(df)} scored  "
              f"range [{df.cm.min():.1f}, {df.cm.max():.1f}]", flush=True)


if __name__ == "__main__":
    main()
