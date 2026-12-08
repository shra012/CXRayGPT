#!/usr/bin/env python3
"""A-2b-SEEDS steps 7-8 helper: C2-lab labels of seed s from existing C2 probabilities (Exp 7 external, Exp 3 arm E).

Exp 7 and Exp 3 arm E ran C2 for all three seeds but wrote the C2-lab binarisation (``pred_*``) only for seed
20261015, the seed whose G-ENC they evaluated. G-ENC_s (s = 20261016/17) needs C2-lab labels of seed s, defined as for the MIMIC seed test and
arm E seed runs: C2 seed s probabilities, then ``binarize_with_params`` with C2 seed s's frozen ``params_val.json``.
This reads only an existing classifier output (no images, no labels, no new external access) and writes a copy
with the ``pred_*`` columns added. Before writing, it checks that the same function reproduces the stored seed-20261015
``pred_*`` columns from the stored seed-20261015 probabilities (D-2b-12).

Usage: python scripts/exp7_c2lab_seed.py --base-run <ext run dir> --seed <s> --out <csv>
       python scripts/exp7_c2lab_seed.py --src <C2_seed{s}.csv> --ref <C2_seed20261015.csv> --seed <s> --out <csv>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import run_records as rr  # noqa: E402
from xraybench.cached_classifiers import PRED_COLUMNS, binarize_with_params  # noqa: E402

PROB_COLUMNS = [c.replace("pred_", "prob_") for c in PRED_COLUMNS]
E2 = REPO / "experiments" / "experiment2" / "runs"


def binarize(df: pd.DataFrame, seed: int):
    ppath = E2 / f"c2_convnext_tiny_224_seed{seed}" / "params_val.json"
    return binarize_with_params(df[PROB_COLUMNS].to_numpy(dtype=np.float64), json.loads(ppath.read_text()), seed), ppath


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-run", type=Path, help="Exp 7 run dir: --src/--ref default to its classifiers/C2_seed*.csv")
    ap.add_argument("--src", type=Path)
    ap.add_argument("--ref", type=Path, help="seed-20261015 C2 file with pred_* (reproduction check)")
    ap.add_argument("--seed", type=int, required=True, choices=(20261016, 20261017))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.base_run is not None:
        cls = a.base_run.resolve() / "classifiers"
        a.src, a.ref = a.src or cls / f"C2_seed{a.seed}.csv", a.ref or cls / "C2_seed20261015.csv"
    if a.src is None or a.ref is None:
        ap.error("give --base-run or both --src and --ref")
    a.src, a.ref, a.out = a.src.resolve(), a.ref.resolve(), a.out.resolve()
    ref = pd.read_csv(a.ref, dtype={"key": str, "study_id": str})
    B15, _ = binarize(ref, 20261015)
    if not np.array_equal(B15, ref[list(PRED_COLUMNS)].to_numpy().astype(np.int8)):
        raise SystemExit("seed 20261015 C2-lab labels are not reproduced from the stored probabilities")
    src = a.src
    df = pd.read_csv(src, dtype={"key": str, "study_id": str})
    if any(c in df.columns for c in PRED_COLUMNS):
        raise SystemExit(f"{src} already has pred_* columns")
    B, ppath = binarize(df, a.seed)
    for j, c in enumerate(PRED_COLUMNS):
        df[c] = B[:, j]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    rec = {"amendment": "A-2b-SEEDS", "deviation": "D-2b-12", "model": "C2-lab", "seed": a.seed, "rows": int(len(df)),
           "source_probs": str(src.relative_to(REPO)), "source_probs_sha256": rr.sha256_file(src),
           "params": str(ppath.relative_to(REPO)), "params_sha256": rr.sha256_file(ppath),
           "reference": str(a.ref.relative_to(REPO)), "seed20261015_reproduced": True, "out_sha256": rr.sha256_file(a.out), "finished_utc": rr.utc_stamp()}
    Path(str(a.out) + ".json").write_text(json.dumps(rec, indent=1))
    print(f"C2-lab seed {a.seed}: {len(df)} rows, params {rec['params_sha256'][:8]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
