"""Stage 0 audit: check every structured-RNA assay's mutation strings against its WT and sequences."""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW = "data/raw/rnagym/fitness_prediction"
ref = pd.read_parquet(f"{RAW}/reference_sheet_final.parquet").set_index("dms_id")
ids = ref[ref.rna_type.isin(["Ribozyme", "tRNA", "Aptamer"])].index

rows = []
for a in ids:
    df = pq.ParquetFile(f"{RAW}/assays/{a}.parquet").read().to_pandas()[["mutant", "dms_score", "sequence"]]
    wt = ref.loc[a, "raw_construct_seq"].upper().replace("T", "U")
    y = pd.to_numeric(df.dms_score, errors="coerce")
    muts = df.mutant.astype(str).str.strip().map(lambda m: [t.strip() for t in m.split(",") if t.strip()])
    nm = muts.map(len)  # 0 = a WT row with an empty mutant string
    ok_ref = ok_seq = 0
    bad = []
    for m, s in zip(muts, df.sequence.str.upper().str.replace("T", "U")):
        seq = list(wt)
        good = True
        for t in m:
            w, p, v = t[0], int(t[1:-1]), t[-1]
            if p < 1 or p > len(wt) or wt[p - 1] != w:
                good = False
                break
            seq[p - 1] = v
        ok_ref += good
        if good and "".join(seq) == s:
            ok_seq += 1
        elif len(bad) < 2:
            bad.append(",".join(m))
    rows.append(dict(assay=a, rna_type=ref.loc[a, "rna_type"], L=len(wt), n=len(df), n_nan=int(y.isna().sum()),
                     n_single=int((nm == 1).sum()), n_double=int((nm == 2).sum()), n_higher=int((nm > 2).sum()),
                     max_muts=int(nm.max()), frac_ref_ok=ok_ref / len(df), frac_seq_ok=ok_seq / len(df),
                     dup_seq=int(df.sequence.duplicated().sum()), y_min=y.min(), y_med=y.median(), y_max=y.max(),
                     wt_score=ref.loc[a, "wt_dms_score"], bad_examples=";".join(bad)))
out = pd.DataFrame(rows)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
out.to_csv("data/processed/audit_structured.csv", index=False)
