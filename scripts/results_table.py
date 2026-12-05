#!/usr/bin/env python3
"""One consolidated table of every headline number, with its interval and its scope.

Written so the paper and the slides draw from one source rather than from scattered log sections.
Reads only committed result files; computes nothing new.

  python scripts/results_table.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ROWS = [
    # setting, claim, value, interval, comparator, status
    ("zero-shot", "macro, released leaderboard (v0.1.1, 31 assays)", "0.2444",
     "[0.1734, 0.3107]", "best published 0.2120 (Evo 2 40B)", "1st of 13; interval contains it"),
    ("zero-shot", "macro, v0.2 branch (29 assays, 27 molecules)", "0.2331",
     "[0.1657, 0.2979]", "EVmutation 0.3034*, RNA-2Di 0.2165", "2nd of 30; 1st full-coverage"),
    ("zero-shot", "RIBOZYMES, released leaderboard", "0.2452",
     "[0.1423, 0.3156]", "Evo 2 40B 0.1081", "RESOLVED, 99.3% of resamples"),
    ("zero-shot", "ribozyme SINGLE mutants, within-count", "0.2694",
     "[0.1726, 0.3665]", "EVmutation 0.233, RNA-2Di 0.178, Evo 2 0.080",
     "1st of 29; resolved vs Evo 2 (100%) and RNA-2Di (96.7%), not vs EVmutation (77.1%)"),
    ("zero-shot", "count-controlled macro (31 assays)", "0.1573",
     "[0.1275, 0.1824]", "no published comparator", "reported alongside every raw figure"),
    ("few-shot", "combined model + latent mechanism (30 assays, 3 splits)", "0.4716",
     "range [0.4474, 0.4951]", "labelled Evo 2 + count 0.2974", "paired +0.2152 [+0.1145, +0.2987], 27/30"),
    ("few-shot", "latent-mechanism model over the 8-expert pool", "+0.0745",
     "[+0.0408, +0.1230]", "8 experts 0.4110", "RESOLVED, 27/30, p 3e-07"),
    ("few-shot", "gain over zero-shot on the same 90% subsets", "+0.1404",
     "[+0.0923, +0.2294]", "zero-shot 0.2424", "unanimous 31/31 (pre-split-fix figure)"),
    ("mechanism", "few-shot gain, assays where folding is INVERTED", "+0.337",
     "n = 4", "the other 27 assays: +0.111", "3x; sign recovery Spearman +0.622"),
    ("mechanism", "compensatory epistasis, where the term fires", "+0.157",
     "12 assays", "over all variants: -0.018", "detectable but too rare to move an assay"),
    ("control", "out-of-scope coding assays, count-controlled", "+0.0185",
     "p 0.25", "in scope 0.1178", "registered test FAILED raw (+0.0882), confound identified"),
    ("control", "Approach 3 learned energetics, held-out", "-0.0464",
     "[-0.0545, -0.0199]", "its own switch-off", "PRIMARY FAILED, wins 1 of 9"),
    ("control", "Approach 3 probing agreement", "+0.0128",
     "[+0.0094, +0.0160]", "Turner 2004", "passes, but 2A3 +0.038 / DMS -0.010"),
    ("control", "pipeline null, macro over 2000 shuffles", "0.0000",
     "sd 0.0094", "observed 0.2444", "0 of 2000 shuffles reach it"),
]

REFINEMENTS = [
    ("pattern-conditional weight blocks", "0.2820", "declined"),
    ("tau tuning", "0.2834", "declined"),
    ("Potts expert", "n/a", "infeasible: only 3 tRNA assays reach depth 100"),
    ("full-pool unsupervised factor analysis", "0.1968", "declined"),
    ("amortized covariate gate", "0.2836", "declined"),
    ("Student-t measurement model", "0.2751", "declined; nu=inf chosen in 9 of 10 folds"),
    ("latent-mechanism model, zero-shot", "0.2991", "accepted on dev, did NOT transfer (-0.0030)"),
    ("ensemble-coupled epistasis (Approach 2)", "0.2776", "declined; comp term too rare"),
    ("latent-mechanism model, FEW-SHOT", "0.4716", "ACCEPTED, replicated on the benchmark"),
]


def main():
    R = pd.DataFrame(ROWS, columns=["setting", "claim", "value", "interval", "comparator",
                                    "status"])
    F = pd.DataFrame(REFINEMENTS, columns=["refinement", "dev macro", "outcome"])
    out = ROOT / "results/RESULTS_TABLE.md"
    with out.open("w") as f:
        f.write("# Consolidated results\n\nEvery headline number with its interval and scope. "
                "Baseline for the development threshold is 0.2853; the zero-shot primary is the "
                "eight-expert hierarchical product of experts of log 17/23.\n\n")
        f.write("## Headline claims\n\n")
        for s in ("zero-shot", "few-shot", "mechanism", "control"):
            f.write(f"\n### {s}\n\n| claim | value | interval | comparator | status |\n"
                    "|---|---|---|---|---|\n")
            for r in R[R.setting == s].itertuples():
                f.write(f"| {r.claim} | **{r.value}** | {r.interval} | {r.comparator} | "
                        f"{r.status} |\n")
        f.write("\n\\* EVmutation is scored on 59.5% of variants (22 of 29 assays).\n")
        f.write("\n## Pre-registered refinements: 9 tested, 1 accepted\n\n"
                "| refinement | development macro | outcome |\n|---|---|---|\n")
        for r in F.itertuples():
            f.write(f"| {r.refinement} | {r._2} | {r.outcome} |\n")
        f.write("\n## Figures\n\n")
        for p in sorted((ROOT / "results/figures").glob("fig*.pdf")):
            f.write(f"- `{p.name}`\n")
    R.to_csv(ROOT / "results/RESULTS_TABLE.csv", index=False)
    print(out.read_text())
    print(f"-> {out} and results/RESULTS_TABLE.csv")


if __name__ == "__main__":
    main()
