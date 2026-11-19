#!/usr/bin/env python3
"""Experiment 5 CPU preparation (val only; no test file is opened).

1. ``subsets``: val-dev = whole patients of the Exp 2 val selection subset (``valsel``) in seeded
   order (seed 20261015) until >= 1,000 studies; val-hold = the official-validate remainder (``offrem``,
   1,230). Lists are written to ``experiments/experiment5/subsets/`` (CSV git-ignored) with a committed
   ``checksums.sha256``.
2. ``query-labels``: K-ENS3 val query labels (A-E5-1): mean over the three seeds of the K-ENS3 val
   probabilities, per-label F1-max thresholds (protocol 5.1 rule) fitted on val **minus val-hold**
   against the CheXbert U-Zero labels of ``target_original``; thresholds -> ``ens3_thresholds.json``
   (committed: 14 numbers), binarised val labels -> runs (git-ignored).

Prints aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import LABELS  # noqa: E402
from xraybench import exp5_retrieve as R  # noqa: E402

SEED = 20261015
EXP = REPO / "experiments" / "experiment5"
SUB = EXP / "subsets"
RUNS = EXP / "runs"
VALSEL = REPO / "experiments" / "experiment2" / "subsets" / "val_selection_subset.csv"
OFFREM = REPO / "experiments" / "experiment2b" / "subsets" / "val_official_validate_remaining.csv"
REF_VAL = REPO / "experiments" / "experiment2" / "runs" / "scoring" / "chexbert" / "ref_target_original_val.csv"
ENS3_VAL = REPO / "experiments" / "experiment2b" / "runs" / "classifier" / "K-ENS3_val_seeds3.csv"
MANIFEST = REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv"
CHEX_COLS = [f"chexbert_{l.lower().replace(' ', '_')}" for l in LABELS]
PROB_COLS = [f"prob_{l.lower().replace(' ', '_')}" for l in LABELS]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ref_uzero(path: Path = REF_VAL) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"study_id": str})
    return pd.DataFrame((d[CHEX_COLS].to_numpy() == 1).astype(np.int8), index=d["study_id"], columns=LABELS)


def cmd_subsets(_args) -> int:
    man = pd.read_csv(MANIFEST, usecols=["study_id", "subject_id", "split"], dtype=str)
    man = man[man["split"] == "val"].set_index("study_id")
    vs = pd.read_csv(VALSEL, dtype=str)["study_id"]
    off = pd.read_csv(OFFREM, dtype=str)["study_id"]
    subj = man.loc[vs, "subject_id"]
    pats = np.array(sorted(subj.unique()))
    order = np.random.default_rng(SEED).permutation(len(pats))
    counts = subj.value_counts()
    chosen, n = [], 0
    for i in order:
        if n >= 1000:
            break
        chosen.append(pats[i])
        n += int(counts[pats[i]])
    dev = [s for s in vs if subj[s] in set(chosen)]
    SUB.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, ids in (("val_dev", dev), ("val_hold", list(off))):
        df = pd.DataFrame({"study_id": ids, "subject_id": man.loc[ids, "subject_id"].to_numpy()})
        p = SUB / f"{name}.csv"
        df.to_csv(p, index=False)
        out[name] = {"n_studies": len(df), "n_patients": int(df["subject_id"].nunique()), "sha256": sha(p)}
    overlap = len(set(man.loc[dev, "subject_id"]) & set(man.loc[list(off), "subject_id"]))
    (SUB / "checksums.sha256").write_text("".join(f"{v['sha256']}  {k}.csv\n" for k, v in out.items()))
    summ = {"seed": SEED, "rule": "val_dev: valsel patients in seeded order until >= 1,000 studies; val_hold: offrem",
            "sets": out, "patients_in_both": overlap, "inputs": {"valsel_sha256": sha(VALSEL), "offrem_sha256": sha(OFFREM)}}
    (SUB / "subsets_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))
    return 0


def cmd_query_labels(_args) -> int:
    from xraybench.metrics import f1_optimal_threshold

    ref = ref_uzero()
    p = pd.read_csv(ENS3_VAL, dtype={"study_id": str})
    seeds = sorted(p["seed"].unique())
    P = p.groupby("study_id")[PROB_COLS].mean()
    off = set(pd.read_csv(OFFREM, dtype=str)["study_id"])
    fit_ids = [s for s in P.index if s not in off]
    Y = ref.loc[fit_ids].to_numpy()
    S = P.loc[fit_ids].to_numpy()
    thr = np.array([f1_optimal_threshold(Y[:, j], S[:, j])["threshold"] for j in range(len(LABELS))])
    B = R.ens3_binarise(P.to_numpy(), thr)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(B, columns=LABELS)
    out.insert(0, "study_id", P.index)
    out.to_csv(RUNS / "kens3_val_labels.csv", index=False)
    rec = {"rule": "A-E5-1: K-ENS3 seed-mean probability >= per-label F1-max threshold (protocol 5.1 rule), fitted on "
                   "val minus val-hold against CheXbert U-Zero labels of target_original",
           "seeds": [int(s) for s in seeds], "n_fit_studies": len(fit_ids),
           "thresholds": {l: round(float(t), 6) for l, t in zip(LABELS, thr)},
           "inputs_sha256": {"kens3_val": sha(ENS3_VAL), "ref_val": sha(REF_VAL), "offrem": sha(OFFREM)},
           "val_positive_rate": {l: round(float(v), 4) for l, v in zip(LABELS, B.mean(0))}}
    (EXP / "ens3_thresholds.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"n_fit": len(fit_ids), "n_val": len(P)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("subsets")
    sp.add_parser("query-labels")
    a = ap.parse_args(argv)
    return {"subsets": cmd_subsets, "query-labels": cmd_query_labels}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
