#!/usr/bin/env python3
"""Amendment A-2b-SEEDS, Exp 7 analysis: 3-seed means of G-ENC_s - G1_s on IU X-ray and VinDr-CXR test.

Seed 20261015 stays the frozen Exp 7 result (``experiments/experiment7/results``). This adds the seed-paired
sensitivity analysis fixed in ``AMENDMENT_SEEDS_2026-12-04.md``: per seed s in {20261015, 20261016, 20261017}
the report label micro-F1 of G-ENC_s and G1_s, exactly as ``scripts/exp7_eval.py external`` computes it (IU:
CheXbert micro-F1-14 vs the reference CheXbert labels; VinDr: generated-report CheXbert U-Zero vs radiologist
labels over the frozen label set), the 3-seed means and the 3-seed mean of the seed-paired difference, with the
same study-level bootstrap (B = 2000, seed 20261015, the same draws for every system and seed). One logged
external access per dataset (``external_access_log_seeds.csv``). Aggregates only.

Usage (xrb-llm or base env): python scripts/exp7_seeds_eval.py [--datasets iu vindr_test]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import exp7_eval as X7  # noqa: E402
from xraybench import CHEXBERT_COLUMNS, LABELS  # noqa: E402
from xraybench.report_metrics import binarize_chexbert  # noqa: E402

SEEDS3 = (20261015, 20261016, 20261017)
LOG = X7.E7 / "external_access_log_seeds.csv"
OUT = X7.E7 / "results" / "seeds3_external.json"


def runs_for(ds: str, s: int):
    """(run dir, generation name) of G-ENC_s and G1_s; seed 20261015 = the frozen Exp 7 run."""
    if s == 20261015:
        return {"G-ENC": (X7.EXT / ds / "run", "G-ENC"), "G1": (X7.EXT / ds / "run", "G1")}
    d = X7.EXT / ds / "seeds" / f"seed{s}"
    return {"G-ENC": (d, f"G-ENC_seed{s}"), "G1": (d, f"G1_seed{s}")}


def references(ds: str, ids):
    if ds == "iu":
        rc = pd.read_csv(X7.EXT / "iu/chexbert_reference.csv", dtype={"study_id": str}).drop_duplicates("study_id")
        Rb = binarize_chexbert(rc.set_index("study_id").loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(float)
        return Rb, list(range(14))
    lb = pd.read_csv(X7.EXT / ds / "labels.csv", dtype={"study_id": str}).set_index("study_id").loc[ids, list(LABELS)]
    lab_set = json.loads((X7.E7 / "build" / "vindr_labels.json").read_text())["label_set"]
    cols = [LABELS.index(n) for n in lab_set["macro_labels"]]
    if not lb.notna().to_numpy()[:, cols].all():
        raise SystemExit("missing reference labels inside the evaluated label set")
    return (lb.fillna(0).to_numpy() == 1).astype(float), cols


def evaluate(ds: str) -> dict:
    from xraybench import exp7_external as XE

    ids = pd.read_csv(X7.EXT / ds / "manifest.csv", dtype={"study_id": str})["study_id"].tolist()
    for s in SEEDS3:
        for run, name in runs_for(ds, s).values():
            if not (run / "chexbert" / f"{name}.csv").exists():
                raise SystemExit(f"missing {run / 'chexbert' / (name + '.csv')}")
    XE.guard_external_access(ds, manifest_path=X7.EXT / ds / "manifest.csv", analysis="evaluation", model_id="seeds3",
                             reason=f"Exp7 A-2b-SEEDS external evaluation ({ds}): G-ENC_s and G1_s, 3 seeds, one invocation",
                             kind="access", n_items=len(ids), log_path=LOG)
    Rb, cols = references(ds, ids)
    fns = {}
    for s in SEEDS3:
        for m, (run, name) in runs_for(ds, s).items():
            G, _ = X7.gen_codes(run, name, ids)
            fns[f"{m}|{s}"] = X7.label_f1_fn(Rb, G, cols)
    for m in ("G-ENC", "G1"):
        parts = [fns[f"{m}|{s}"] for s in SEEDS3]
        fns[f"{m}|mean3"] = (lambda ps: (lambda W=None: {"micro_f1": np.mean([p(W)["micro_f1"] for p in ps], 0)}))(parts)
    points, reps = X7.run_boot(fns, ids)
    frozen = json.loads((X7.RES / f"external_{ds}.json").read_text())["reports"]
    for m in ("G-ENC", "G1"):          # the seed-20261015 values must reproduce the frozen Exp 7 result
        # the frozen file stores values rounded to 6 decimals (D-2b-14)
        if abs(points[f"{m}|20261015"]["micro_f1"] - frozen[m]["micro_f1"]["point"]) > 5e-7:
            raise SystemExit(f"{ds} {m} seed 20261015 does not reproduce the frozen Exp 7 value")
    out = {"dataset": ds, "n_studies": len(ids), "metric": "micro_f1 as exp7_eval.py external",
           "bootstrap": "study level, B=2000, seed 20261015, shared draws", "per_seed": {}, "seeds3_mean": {}}
    for s in SEEDS3:
        a, b = f"G1|{s}", f"G-ENC|{s}"
        out["per_seed"][str(s)] = {"G-ENC": X7.summ(points[b]["micro_f1"], reps[b]["micro_f1"]),
                                   "G1": X7.summ(points[a]["micro_f1"], reps[a]["micro_f1"]),
                                   "G-ENC - G1": X7.delta(points[a]["micro_f1"], points[b]["micro_f1"],
                                                          reps[a]["micro_f1"], reps[b]["micro_f1"])}
    a, b = "G1|mean3", "G-ENC|mean3"
    out["seeds3_mean"] = {"G-ENC": X7.summ(points[b]["micro_f1"], reps[b]["micro_f1"]),
                          "G1": X7.summ(points[a]["micro_f1"], reps[a]["micro_f1"]),
                          "G-ENC - G1": X7.delta(points[a]["micro_f1"], points[b]["micro_f1"],
                                                 reps[a]["micro_f1"], reps[b]["micro_f1"])}
    out["genc_seed_sd"] = statistics.stdev(points[f"G-ENC|{s}"]["micro_f1"] for s in SEEDS3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["iu", "vindr_test"])
    args = ap.parse_args(argv)
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; not overwritten")
    res = {"amendment": "A-2b-SEEDS", "status": "post-test sensitivity; seed 20261015 stays the frozen Exp 7 result",
           "datasets": {ds: evaluate(ds) for ds in args.datasets}}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({ds: {k: round(v["seeds3_mean"][k]["point"], 4) for k in v["seeds3_mean"]}
                      for ds, v in res["datasets"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
