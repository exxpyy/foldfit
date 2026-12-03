#!/usr/bin/env python3
"""Approach 3: score every variant with frozen learned energetics, and with its switch-off.

For each assay writes data/processed/scores_energetics/<tag>/<assay>.parquet with
  soft_learned   score_{theta_hat, gamma_hat}(x) - score(wt)       the learned model
  soft_turner    score_{0, gamma_hat}(x) - score(wt)               switch-off: theta = 0
plus mutant, n_mut, y, so they line up with data/processed/scores/<assay>.parquet row by row.

Usage:
  python scripts/score_energetics.py --config configs/energetics.json --split dev --workers 31
  python scripts/score_energetics.py --config configs/energetics_logo/<group>.json --assays A B ...
Held-out assays need --one-shot (PREREG amendment covering Approach 3) and are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from foldfit.models import energetics as en  # noqa: E402
from foldfit.structures import db_to_pairs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_P = None


def _init(pairs, theta, gamma):
    global _P
    _P = (pairs, theta, gamma)


def _work(seq):
    pairs, theta, gamma = _P
    a, _ = en.score_and_grad(seq, pairs, theta, gamma, need_grad=False)
    b, _ = en.score_and_grad(seq, pairs, np.zeros(en.K), gamma, need_grad=False)
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "held-out"])
    ap.add_argument("--assays", nargs="*")
    ap.add_argument("--workers", type=int, default=31)
    ap.add_argument("--one-shot", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    theta, gamma = np.array(cfg["params"][:en.K]), float(cfg["params"][en.K])
    tag = Path(a.config).stem if "logo" not in a.config else f"logo_{Path(a.config).stem}"
    out_dir = ROOT / f"data/processed/scores_energetics/{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").set_index("assay_id")
    ref = pd.read_csv(ROOT / "data/processed/reference_structures.csv").set_index("assay_id")
    assays = a.assays or reg.index[reg.split == a.split].tolist()
    held = [x for x in assays if reg.loc[x, "split"] == "held-out"]
    if held and not a.one_shot:
        raise SystemExit(f"held-out assays {held} need --one-shot")
    print(f"theta {dict(zip(en.FEATURES, theta.round(2)))}  gamma {gamma:.2f}  -> {out_dir}", flush=True)
    for x in sorted(assays, key=lambda v: reg.loc[v, "length"]):
        path = out_dir / f"{x}.parquet"
        if path.exists():
            if reg.loc[x, "split"] == "held-out":
                raise SystemExit(f"{path} exists: held-out is scored once")
            continue
        d = pd.read_parquet(ROOT / f"data/processed/scores/{x}.parquet",
                            columns=["mutant", "n_mut", "y", "sequence"])
        pairs = db_to_pairs(reg.loc[x, "ref_structure"])
        wt = ref.loc[x, "wt_seq"]
        with Pool(a.workers, initializer=_init, initargs=(pairs, theta, gamma)) as pool:
            res = list(tqdm(pool.imap(_work, d.sequence, chunksize=32), total=len(d), desc=x,
                            leave=False, mininterval=30))
            w = pool.apply(_work, (wt,))
        r = np.array(res)
        out = d[["mutant", "n_mut", "y"]].assign(soft_learned=r[:, 0] - w[0], soft_turner=r[:, 1] - w[1])
        out.to_parquet(path, index=False)
        print(f"{x}: {len(out)} variants", flush=True)


if __name__ == "__main__":
    main()
