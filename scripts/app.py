#!/usr/bin/env python3
"""FOLD-FIT live demo server: fold any sequence on demand and show what our scores see.

This is a presentation tool for the talk, not a results pipeline. Every number it shows comes from
the same `foldfit.physics` functions the real experiments use, with real ViennaRNA doing the folding
(PROJECT.md rule 5: never reimplement it), so nothing here is a separate approximate model. It
produces no results that enter the paper.

What it is for. The hypothesis is that mutations act by shifting the conformational ensemble. That is
hard to see in a table of Spearman correlations and immediate when you click a nucleotide and watch
the base-pair probability matrix change. The page also loads the measured fitness of the real
variants of a real assay, so you can see where the ensemble signal tracks function and where it does
not -- including `Janzen_2022_fam31_ribozyme`, one of the five assays log 19 reports as failures.

Stdlib only: no Flask, no FastAPI, nothing added to the environment.

  source .venv/bin/activate
  python scripts/app.py                      # then open http://127.0.0.1:8787

On SCC, forward the port from your laptop first:
  ssh -N -L 8787:localhost:8787 <user>@scc1.bu.edu          # login node, or
  ssh -N -L 8787:localhost:8787 -J <user>@scc1.bu.edu <user>@<compute-node>

It binds 127.0.0.1 by default and deliberately refuses to listen on the cluster network: the server
has no authentication and folds arbitrary input, so it must not be reachable by other users.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from foldfit.evaluate import rint  # noqa: E402
from foldfit.physics import pair_marginals, raw_scores, relative_scores, rt

import RNA  # noqa: E402  (after foldfit, which sets ViennaRNA's defaults)

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "webapp"
MAX_LEN = 500                      # refuse longer input: folding is O(n^3) and this is interactive
BPP_FLOOR = 0.001                  # matrix entries below this are not sent
DEMOS = ["Roberts_2023_hh_ribozyme", "Roberts_2023_tw_ribozyme",
         "Janzen_2022_fam31_ribozyme", "Roberts_2023_cepeb3_ribozyme"]
BUILD = "2026-12-04c proxy-safe paths"
ASSAYS: dict[str, dict] = {}
MODEL: dict = {}        # fitted weights of the combined model and of MechMix-ZS


def load_model():
    """The fitted parameters of the published model, read from the committed result files.

    Nothing is refitted here. The expert weights are the out-of-fold values of the hierarchical
    product of experts averaged over the 15 family-group folds, and the MechMix-ZS position weights
    are the same average over its own folds. Both are reported in the log; the demo only applies
    them.
    """
    J = json.loads((ROOT / "results/hier_picks_all.json").read_text())
    pool = J["pool"]
    w = {t: np.array([np.mean([f["weights"][t][e] for f in J["picks"]]) for e in pool])
         for t in ("Ribozyme", "tRNA", "Aptamer")}
    M = json.loads((ROOT / "results/mechmix_zs_picks_all.json").read_text())
    MODEL.update(pool=pool, weights=w,
                 mech_w=np.array([x["w"] for x in M]).mean(0),
                 mech_b1=float(np.mean([x["b1"] for x in M])),
                 mech_b2=float(np.mean([x["b2"] for x in M])),
                 mech_features=["intercept", "paired", "is A", "is C", "is G",
                                "dist to opposite state", "position", "conservation", "has CM"])
    print(f"  model: {len(pool)} experts; ribozyme weights "
          + ", ".join(f"{e} {v:+.3f}" for e, v in zip(pool, w["Ribozyme"])))
    print(f"  MechMix-ZS: b1 {MODEL['mech_b1']:+.3f}  b2 {MODEL['mech_b2']:+.3f}")


# ----------------------------------------------------------------------------- data

def load_assays(ids=DEMOS) -> None:
    """Wild type, reference structure and the measured variants of each demo assay."""
    reg = pd.read_csv(ROOT / "data/processed/assay_registry.csv").set_index("assay_id")
    ref = pd.read_parquet(ROOT / "data/raw/rnagym/fitness_prediction/reference_sheet_final.parquet")
    ref = ref.set_index("dms_id")
    try:
        oof = pd.read_csv(ROOT / "results/hier_oof_all.csv").set_index("assay").rho.to_dict()
    except FileNotFoundError:
        oof = {}
    for a in ids:
        if a not in reg.index:
            print(f"  skip {a}: not in the registry")
            continue
        r = reg.loc[a]
        wt = ref.loc[a, "raw_construct_seq"].upper().replace("T", "U")
        # the processed table, not the raw one: it is already T->U converted and numeric, and two
        # of the raw assay parquets carry duplicate unnamed columns that pyarrow refuses to scan
        pool = MODEL["pool"]
        src = pd.read_parquet(ROOT / f"data/processed/scores/{a}.parquet")
        cmf = ROOT / f"data/processed/cm_scores/{a}.parquet"
        src = (src.merge(pd.read_parquet(cmf), on="mutant", how="left") if cmf.exists()
               else src.assign(cm=np.nan))
        src = src.replace([np.inf, -np.inf], np.nan)
        src = src[np.isfinite(src.y)].reset_index(drop=True)
        seqs = src.sequence.str.upper().str.replace("T", "U", regex=False)
        fit = dict(zip(seqs, src.y.astype(float)))
        # the experts, rank-inverse-normal transformed within the assay exactly as the model does,
        # and the model's own prediction for every measured variant
        Z = np.column_stack([rint(src[e].to_numpy(float)) if e in src.columns
                             else np.full(len(src), np.nan) for e in pool])
        wv = MODEL["weights"][r.rna_type]
        pred = np.nan_to_num(Z) @ wv
        expert_by_seq = {sq: z for sq, z in zip(seqs, Z)}
        pred_by_seq = dict(zip(seqs, pred))
        pred_rank = pd.Series(pred).rank(pct=True).to_numpy()
        y_rank = src.y.rank(pct=True).to_numpy()
        predpct_by_seq = dict(zip(seqs, pred_rank))
        ypct_by_seq = dict(zip(seqs, y_rank))
        lo, hi = float(src.y.quantile(0.02)), float(src.y.quantile(0.98))
        # The wild type is not always among the measured variants (it is absent from
        # Roberts_2023_hh_ribozyme). Where it is missing there is no measured baseline, so the page
        # must compare against the assay median and say which reference it used, never against 0.
        ASSAYS[a] = dict(id=a, wt=wt, ref_db=str(r.ref_structure), rna_type=r.rna_type,
                         length=int(r.length), n_variants=len(src), split=str(r.split),
                         rfam=None if pd.isna(r.rfam_family) else str(r.rfam_family),
                         ref_source=str(r.ref_structure_source), fitness=fit,
                         y_lo=lo, y_hi=hi, y_wt=fit.get(wt),
                         y_med=float(src.y.median()),
                         experts=expert_by_seq, pred=pred_by_seq,
                         predpct=predpct_by_seq, ypct=ypct_by_seq, weights=wv,
                         q=mech_q(wt, str(r.ref_structure), src, pool),
                         our_rho=oof.get(a), n_measured=len(fit))
        print(f"  {a:32s} {len(wt):3d} nt  {len(fit):7,d} measured variants"
              f"  our rho {oof.get(a, float('nan')):+.3f}")


def mech_q(wt: str, db: str, src: pd.DataFrame, pool) -> list:
    """MechMix-ZS's per-position posterior that a position matters beyond the folding ensemble.

    Same features as scripts/mechmix_zs.py, including the conservation covariate derived from the
    covariance-model score, and the same fitted weights averaged over folds. Returns [] when the
    reference structure and construct disagree in length, so the page can simply omit the track.
    """
    if len(db) != len(wt):
        return []
    import re
    L = len(wt)
    paired = np.array([c != "." for c in db], float)
    d = np.zeros(L)
    for i in range(L):
        k = 1
        while i - k >= 0 or i + k < L:
            if (i - k >= 0 and paired[i - k] != paired[i]) or \
               (i + k < L and paired[i + k] != paired[i]):
                break
            k += 1
        d[i] = min(k, L) / L
    seq = np.array(list(wt))
    # conservation from the CM score, label-free, as in mechmix_zs.load
    cons = np.zeros(L); has_cm = 0.0
    if "cm" in src.columns and src.cm.notna().mean() > 0.5:
        has_cm = 1.0
        MUT = re.compile(r"^([ACGU])(\d+)([ACGU])$")
        tot = np.zeros(L); cnt = np.zeros(L)
        cmv = -src.cm.to_numpy(float)
        for i, m in enumerate(src.mutant.astype(str).to_numpy()):
            if not np.isfinite(cmv[i]):
                continue
            for tok in m.split(","):
                g = MUT.match(tok.strip())
                if g:
                    j = int(g.group(2)) - 1
                    if 0 <= j < L:
                        tot[j] += cmv[i]; cnt[j] += 1
        with np.errstate(invalid="ignore"):
            cons = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        mu = np.nanmean(cons) if np.isfinite(cons).any() else 0.0
        sd = np.nanstd(cons) if np.isfinite(cons).any() else 1.0
        cons = np.nan_to_num((cons - mu) / (sd if sd > 1e-9 else 1.0))
    F = np.column_stack([np.ones(L), paired, (seq == "A").astype(float),
                         (seq == "C").astype(float), (seq == "G").astype(float),
                         d, np.arange(L) / max(L - 1, 1), cons, np.full(L, has_cm)])
    q = 1.0 / (1.0 + np.exp(-(F @ MODEL["mech_w"])))
    return [round(float(v), 4) for v in q]


@lru_cache(maxsize=4096)
def fold(seq: str) -> tuple:
    """Fold once and cache: MFE structure and energy, ensemble free energy, pair marginals."""
    fc = RNA.fold_compound(seq)
    mfe_s, mfe_e = fc.mfe()
    fc.exp_params_rescale(mfe_e)
    _, g = fc.pf()
    P, unp = pair_marginals(fc, len(seq))
    return mfe_s, float(mfe_e), float(g), P, unp


@lru_cache(maxsize=64)
def wt_bundle(assay: str) -> tuple:
    a = ASSAYS[assay]
    _, _, _, P, unp = fold(a["wt"])
    return raw_scores(a["wt"], a["ref_db"], wt_marginals=(P, unp)), (P, unp)


def bpp_payload(P: np.ndarray) -> list:
    """Upper-triangle pairs only, so i < j always. Returning both orientations made the arc
    diagram compute a negative ellipse radius and throw."""
    i, j = np.nonzero(P > BPP_FLOOR)
    return [[int(min(x, y)), int(max(x, y)), round(float(P[x, y]), 4)]
            for x, y in zip(i, j) if x != y]


def clean(seq: str) -> str:
    s = re.sub(r"\s+", "", seq).upper().replace("T", "U")
    if not s:
        raise ValueError("empty sequence")
    if len(s) > MAX_LEN:
        raise ValueError(f"sequence is {len(s)} nt; this demo folds up to {MAX_LEN}")
    bad = set(s) - set("ACGU")
    if bad:
        raise ValueError(f"not a nucleotide sequence: unexpected {sorted(bad)}")
    return s


# ----------------------------------------------------------------------------- handlers

# per-assay fields that are internal lookup tables, not payload
_HEAVY = {"fitness", "experts", "pred", "predpct", "ypct", "q"}


def api_assays() -> dict:
    out = []
    for a in ASSAYS.values():
        d = {k: v for k, v in a.items() if k not in _HEAVY}
        d["weights"] = {e: round(float(w), 4) for e, w in zip(MODEL["pool"], a["weights"])}
        out.append(d)
    return {"build": BUILD, "assays": out, "pool": MODEL["pool"],
            "mech_features": MODEL["mech_features"],
            "mech_w": [round(float(v), 3) for v in MODEL["mech_w"]]}


def api_fold(body: dict) -> dict:
    """Fold an arbitrary sequence with no reference structure: ensemble quantities only."""
    seq = clean(body["seq"])
    mfe_s, mfe_e, g, P, unp = fold(seq)
    return dict(seq=seq, n=len(seq), mfe=mfe_s, mfe_energy=mfe_e, g_ens=g,
                log_z=-g / rt(), bpp=bpp_payload(P), unpaired=[round(float(v), 4) for v in unp],
                paired_expect=float((1.0 - unp).sum()))


def api_score(body: dict) -> dict:
    """Score a sequence against a demo assay's wild type and reference structure."""
    assay = body["assay"]
    if assay not in ASSAYS:
        raise ValueError(f"unknown assay {assay!r}")
    a = ASSAYS[assay]
    seq = clean(body["seq"])
    if len(seq) != len(a["wt"]):
        raise ValueError(f"this assay's construct is {len(a['wt'])} nt; got {len(seq)}. "
                         "Reference-structure scores need the same length; use free-fold mode "
                         "for a sequence of your own.")
    wt_raw, wt_marg = wt_bundle(assay)
    mfe_s, mfe_e, g, P, unp = fold(seq)
    rel = relative_scores(raw_scores(seq, a["ref_db"], wt_marginals=wt_marg), wt_raw)
    muts = [dict(pos=i, wt=w, mut=m) for i, (w, m) in enumerate(zip(a["wt"], seq)) if w != m]
    y = a["fitness"].get(seq)
    out = dict(seq=seq, n=len(seq), assay=assay, mfe=mfe_s, mfe_energy=mfe_e, g_ens=g,
               bpp=bpp_payload(P), unpaired=[round(float(v), 4) for v in unp],
               wt_bpp=bpp_payload(wt_marg[0]),
               wt_unpaired=[round(float(v), 4) for v in wt_marg[1]],
               mutations=muts, n_mut=len(muts),
               scores={k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                       for k, v in rel.items() if not isinstance(v, bool)},
               incompatible=bool(rel.get("incompatible", False)),
               measured=y, measured_available=y is not None,
               y_lo=a["y_lo"], y_hi=a["y_hi"], y_wt=a["y_wt"], y_med=a["y_med"])
    # the headline score of the project's primary zero-shot comparison, named explicitly
    out["primary"] = dict(name="bhatt (reference-free ensemble overlap with WT)",
                          value=rel.get("bhatt"))

    # --- what the actual published model says about this variant ---------------------
    # The language-model experts are precomputed per variant and cannot be evaluated on a sequence
    # that was never assayed, so the combined model is only available for library variants. That
    # limit is reported to the page rather than hidden behind a plausible-looking number.
    out["q"] = a["q"]
    out["mech"] = dict(b1=MODEL["mech_b1"], b2=MODEL["mech_b2"],
                       mech_term=(MODEL["mech_b2"] * sum(a["q"][m["pos"]] for m in muts)
                                  if a["q"] else None))
    z = a["experts"].get(seq)
    if z is None:
        out["model"] = dict(available=False,
                            why="This variant is not in the measured library, so the language-model "
                                "and covariance-model experts have no precomputed value for it. "
                                "Folding is computed live; the combined model is not.")
    else:
        pool, w = MODEL["pool"], a["weights"]
        contrib = [dict(expert=e, z=(None if not np.isfinite(zi) else round(float(zi), 3)),
                        weight=round(float(wi), 3),
                        contribution=(0.0 if not np.isfinite(zi) else round(float(wi * zi), 4)),
                        missing=not np.isfinite(zi))
                   for e, zi, wi in zip(pool, z, w)]
        out["model"] = dict(available=True, contributions=contrib,
                            score=round(float(a["pred"][seq]), 4),
                            pred_pct=round(float(a["predpct"][seq]), 4),
                            measured_pct=round(float(a["ypct"][seq]), 4))
    return out


ROUTES = {"/api/assays": lambda b: api_assays(), "/api/fold": api_fold, "/api/score": api_score}


class Handler(BaseHTTPRequestHandler):
    server_version = "foldfit-demo"

    def log_message(self, fmt, *args):            # one tidy line per request
        print(f"  {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}", flush=True)

    def _send(self, code, payload, ctype="application/json"):
        # default=float so numpy scalars (float64 from pandas) serialize rather than 500
        data = (payload if isinstance(payload, bytes)
                else json.dumps(payload, default=float).encode())
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _route(path: str):
        """Match API routes by suffix, so a reverse-proxy prefix does not break routing."""
        for r in ROUTES:
            if path == r or path.endswith(r):
                return r
        return None

    def do_GET(self):
        path = self.path.split("?")[0]
        r = self._route(path)
        if r:
            return self._handle(r, {})
        name = ("index.html" if path.endswith("/") or path.endswith("/index.html")
                else path.rsplit("/", 1)[-1])
        f = (WEB / name).resolve()
        if not str(f).startswith(str(WEB.resolve())) or not f.is_file():
            return self._send(404, {"error": "not found"})
        ctype = {".html": "text/html", ".js": "text/javascript",
                 ".css": "text/css"}.get(f.suffix, "application/octet-stream")
        self._send(200, f.read_bytes(), ctype + "; charset=utf-8")

    def do_POST(self):
        path = self._route(self.path.split("?")[0]) or self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1 << 20:
            return self._send(413, {"error": "payload too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError as e:
            return self._send(400, {"error": f"bad JSON: {e}"})
        self._handle(path, body)

    def _handle(self, path, body):
        fn = ROUTES.get(path)
        if fn is None:
            return self._send(404, {"error": f"no route {path}"})
        try:
            self._send(200, fn(body))
        except (ValueError, KeyError) as e:
            self._send(400, {"error": str(e)})
        except Exception as e:                      # noqa: BLE001 - a demo must not die silently
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1",
                    help="loopback by default; the server has no authentication")
    ap.add_argument("--assays", nargs="*", default=DEMOS)
    a = ap.parse_args()
    print("loading the fitted model:")
    load_model()
    print("loading demo assays:")
    load_assays(a.assays)
    if not ASSAYS:
        raise SystemExit("no demo assays loaded")
    print(f"\nFOLD-FIT demo on http://{a.host}:{a.port}  (Ctrl-C to stop)")
    if a.host not in ("127.0.0.1", "localhost"):
        print("  WARNING: not bound to loopback. This server has no authentication and folds "
              "arbitrary input; on a shared cluster keep it on 127.0.0.1 and use an SSH tunnel.")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
