#!/usr/bin/env python3
"""Experiment 7 subgroup evaluation (DESIGN.md sections 4 and 8; frozen plan T1-T8), CPU only.

Reads EXISTING per-study outputs (no inference) and the git-ignored subgroup table. One invocation per
factor; on the test split each invocation is one logged access through ``xraybench.evaluate.guard_split_access``
(experiment ``experiment7``, reason "Exp7 planned access T<n>/17: ...") made BEFORE any test output is read.

Systems (test = Phase 7 files of Exp 2 / 2b; val = the same systems' val outputs, official-validate stratum)
* reports (CheXbert U-Zero vs CheXbert of ``target_original``): G-ENC, G1 (s20261015), LLaVA-Rad, L* (G3-C2lab)
* classifiers (manifest U-Zero labels, seed-averaged): K-ENS3, C2, C1

Per factor F with levels a, b (S8: >=75 vs <60 tested; 60-74 descriptive): per-level estimates with
patient-cluster bootstrap CIs, and interactions Delta_a - Delta_b on SHARED patient draws (one PatientBootstrap
over the whole population; each replicate's study weights are masked per level, so a patient with studies in
both levels contributes to both in the same replicate). Two-sided bootstrap p (protocol 6).
* family S:     G-ENC micro-F1-14 interaction; K-ENS3 macro-AUROC interaction (labels of the 9 with >= 30
                positives in both levels; S4: G-ENC only)
* family S-gap: (G-ENC - LLaVA-Rad) micro-F1-14 interaction
* descriptive:  every other per-level value, G-ENC - G1 gap interaction, full-9 AUROC, S4 false-positive rate
                (normals: >= 1 pathology label called) and miss rate (abnormals: none of its reference
                pathology labels called; classifiers at val F1-max thresholds fitted on val, per seed)
Holm runs in ``summarize`` (reads only the per-factor aggregate JSONs).

Usage
  exp7_subgroups_eval.py factor --split val --factor S1 --out-dir <dir>                      (preflight)
  exp7_subgroups_eval.py factor --split test --factor S1 --test-run --reason "Exp7 planned access T1/17: ..."
  exp7_subgroups_eval.py summarize --in-dir <dir> --out <json>
Outputs are aggregates only (no study ids, no text).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import CHEXBERT_COLUMNS, LABEL_COLUMNS, LABELS, PRIMARY_IDX, PROB_COLUMNS  # noqa: E402
from xraybench import metrics as M  # noqa: E402
from xraybench.report_metrics import binarize_chexbert, chexbert_f1_fn  # noqa: E402
from xraybench.stats import PatientBootstrap, holm, paired_p_value, percentile_ci  # noqa: E402

E7 = REPO / "experiments/experiment7"
TAB = E7 / "runs/subgroups/assignment.csv"
B, SEED, KEY = 2000, 20261015, "chexbert_micro_f1_14"
FACTORS = {  # id: (column, tested levels a, b, extra descriptive levels, plan number)
    "S1": ("S1_view", "PA", "AP", (), 1), "S2": ("S2_setting_in_AP", "portable", "non_portable", (), 2),
    "S3": ("S3_lateral", "yes", "no", (), 3), "S4": ("S4_normal", "normal", "abnormal", (), 4),
    "S5": ("S5_mscxr_subject", "yes", "no", (), 5), "S6": ("S6_target_source", "fallback", "sectioned", (), 6),
    "S7": ("S7_sex", "F", "M", (), 7), "S8": ("S8_age_band", ">=75", "<60", ("60-74",), 8)}
PATH_IDX = [j for j, n in enumerate(LABELS) if n not in ("No Finding", "Support Devices")]
S2B, S2 = REPO / "experiments/experiment2b/runs", REPO / "experiments/experiment2/runs"
FILES = {
    "test": {"ref": [S2 / "scoring/test/chexbert/ref_target_original_test.csv"],
             "reports": {"G-ENC": [S2B / "test/scoring/chexbert/G-ENC_seed20261015_test_ckpt100.csv"],
                         "G1": [S2 / "scoring/test/chexbert/G1_seed20261015_test_ckpt50.csv"],
                         "LLaVA-Rad": [S2 / "scoring/test/chexbert/EXT_test.csv"],
                         "L*": [S2B / "test/scoring/chexbert/G3-C2lab_seed20261015_test_ckpt50.csv"]},
             "cls": {"K-ENS3": S2B / "test/classifier/K-ENS3_test_seeds3.csv",
                     "C2": S2 / "scoring/test/merged/C2_test_seeds3.csv",
                     "C1": S2 / "scoring/test/merged/C1_test_seeds3.csv"}},
    "val": {"ref": [S2 / "scoring/chexbert/ref_target_original_val.csv"],
            "reports": {"G-ENC": [S2B / "step2/scoring/chexbert/G-ENC_seed20261015_valsel_ckpt100.csv",
                                  S2B / "step2/scoring/chexbert/G-ENC_seed20261015_offrem_ckpt100.csv"],
                        "G1": [S2 / "scoring/chexbert/G1_seed20261015_valfull_ckpt50.csv"],
                        # no LLaVA-Rad val generations: G1 stands in so the S-gap code path runs (preflight only)
                        "LLaVA-Rad": [S2 / "scoring/chexbert/G1_seed20261015_valfull_ckpt50.csv"]},
            "cls": {"K-ENS3": S2B / "classifier/K-ENS3_val_seeds3.csv",
                    "C2": REPO / "experiments/experiment2/predictions/C2_val_seeds3.csv",
                    "C1": REPO / "experiments/experiment2/predictions/C1_val_seeds3.csv"}},
}
VAL_THRESHOLD_FILES = FILES["val"]["cls"]


def _codes(paths, ids) -> np.ndarray:
    d = pd.concat([pd.read_csv(p, dtype={"study_id": str}) for p in paths]).drop_duplicates("study_id")
    d = d.set_index("study_id")
    miss = len(set(ids) - set(d.index))
    if miss:
        raise SystemExit(f"{miss} population studies missing from a CheXbert file")
    return binarize_chexbert(d.loc[ids, list(CHEXBERT_COLUMNS)].to_numpy(), "u_zero").astype(np.float64)


def _probs(path, ids) -> Dict[int, np.ndarray]:
    d = pd.read_csv(path, dtype={"study_id": str})
    out = {}
    for s, g in d.groupby("seed"):
        g = g.drop_duplicates("study_id").set_index("study_id")
        if len(set(ids) - set(g.index)):
            raise SystemExit("population studies missing from a prediction file")
        out[int(s)] = g.loc[ids, list(PROB_COLUMNS)].to_numpy(float)
    return out


def val_thresholds(model: str) -> Dict[int, np.ndarray]:
    """Per-seed, per-label F1-max thresholds fitted on the whole val split (protocol 5.1 rule)."""
    from xraybench import evaluate as E

    man, _ = E.load_manifest()
    v = man[man["split"] == "val"].astype({"study_id": str}).set_index("study_id")
    P = _probs(VAL_THRESHOLD_FILES[model], v.index.tolist())
    Y = v[list(LABEL_COLUMNS)].to_numpy().astype(int)
    return {s: np.array([M.f1_optimal_threshold(Y[:, j], p[:, j])["threshold"] for j in range(len(LABELS))])
            for s, p in P.items()}


def load(split: str):
    from xraybench import evaluate as E

    tab = pd.read_csv(TAB, dtype=str, keep_default_na=False)
    tab = tab[tab["split"] == split]
    if split == "val":
        tab = tab[tab["V1_val_source"] == "official"]
    tab = tab.reset_index(drop=True)
    ids = tab["study_id"].tolist()
    man, _ = E.load_manifest()
    man = man.astype({"study_id": str}).set_index("study_id")
    Y = man.loc[ids, list(LABEL_COLUMNS)].to_numpy().astype(int)
    F = FILES[split]
    R = _codes(F["ref"], ids)
    reps = {m: _codes(p, ids) for m, p in F["reports"].items()}
    cls = {m: _probs(p, ids) for m, p in F["cls"].items()}
    return tab, Y, R, reps, cls


def macro_auroc(Y, P_seeds, W, cols) -> np.ndarray:
    return np.mean([np.nanmean(np.stack([M.auroc(Y[:, j], P[:, j], W) for j in cols], 0), 0)
                    for P in P_seeds.values()], 0)


def _wmean(x, W):
    den = W.sum(1)
    return np.where(den > 0, (W @ x) / np.where(den > 0, den, 1), np.nan)


def run_factor(split: str, fid: str, data, thr) -> dict:
    tab, Y, R, reps, cls = data
    col, a, b, extra, _ = FACTORS[fid]
    levels = [a, b, *extra]
    masks = {lv: (tab[col] == lv).to_numpy() for lv in levels}
    sizes = {lv: {"studies": int(m.sum()), "patients": int(tab.loc[m, "subject_id"].nunique())} for lv, m in masks.items()}
    excluded = int((~np.any(np.stack(list(masks.values())), 0)).sum())
    out = {"factor": fid, "column": col, "split": split, "levels": levels, "tested_contrast": [a, b], "sizes": sizes,
           "excluded_studies": excluded, "n_boot": B, "boot_seed": SEED}
    if min(sizes[a]["studies"], sizes[b]["studies"]) == 0:
        out["status"] = "not estimable (a level is empty on this split)"
        return out
    min_pos = 30 if split == "test" else 5
    prim = list(PRIMARY_IDX)
    endpoint_cols = [j for j in prim if Y[masks[a], j].sum() >= min_pos and Y[masks[b], j].sum() >= min_pos]
    out["auroc_endpoint_labels"] = [LABELS[j] for j in endpoint_cols]
    out["auroc_rule"] = f"labels of the 9 with >= {min_pos} positives in both tested levels"
    with_auroc = fid != "S4"
    f1fns = {m: chexbert_f1_fn(R, G) for m, G in reps.items()}
    pathR = R[:, PATH_IDX]
    Yp = Y[:, PATH_IDX]

    def metrics(W) -> Dict[str, np.ndarray]:
        o = {}
        for m, f in f1fns.items():
            r = f(W)
            o[f"{m}|micro_f1_14"], o[f"{m}|macro_f1_14"] = r[KEY], r["chexbert_macro_f1_14"]
        if with_auroc:
            for m, P in cls.items():
                o[f"{m}|macro_auroc_endpoint"] = macro_auroc(Y, P, W, endpoint_cols) if endpoint_cols else np.full(len(W), np.nan)
                o[f"{m}|macro_auroc_9"] = macro_auroc(Y, P, W, prim)
        if fid == "S4":  # FPR on normals / miss rate on abnormals (whichever level is being evaluated)
            for m, G in reps.items():
                called = G[:, PATH_IDX].max(1)
                hit = (G[:, PATH_IDX] * pathR).max(1)
                o[f"{m}|any_pathology_called"], o[f"{m}|any_true_pathology_called"] = _wmean(called, W), _wmean(hit, W)
            for m, P in cls.items():
                cs, hs = [], []
                for s, p in P.items():
                    c = (p >= thr[m][s][None, :]).astype(float)[:, PATH_IDX]
                    cs.append(_wmean(c.max(1), W))
                    hs.append(_wmean((c * Yp).max(1), W))
                o[f"{m}|any_pathology_called"], o[f"{m}|any_true_pathology_called"] = np.mean(cs, 0), np.mean(hs, 0)
        return o

    n = len(tab)
    points = {lv: {k: float(v[0]) for k, v in metrics(masks[lv][None, :].astype(float)).items()} for lv in levels}
    boot = PatientBootstrap(tab["subject_id"].to_numpy(), n_boot=B, seed=SEED)
    reps_ = {lv: {} for lv in levels}
    for rows in boot.chunks():
        W = boot.weights(rows)
        for lv in levels:
            for k, v in metrics(W * masks[lv][None, :]).items():
                reps_[lv].setdefault(k, np.full(B, np.nan))[rows] = v

    def summ(point, r):
        lo, hi = percentile_ci(r)
        return {"point": point, "ci_low": lo, "ci_high": hi, "se_boot": float(np.nanstd(r, ddof=1)),
                "n_dropped": int(np.isnan(r).sum())}

    out["per_level"] = {lv: {k: summ(points[lv][k], reps_[lv][k]) for k in points[lv]} for lv in levels}

    def inter(fa, name):
        pa, pb = fa(points[a]), fa(points[b])
        ra, rb = fa(reps_[a]), fa(reps_[b])
        d = ra - rb
        s = summ(pa - pb, d)
        s["p_value"] = paired_p_value(d)
        s["what"] = name
        return s

    I = {}
    I["S|G-ENC micro_f1_14"] = inter(lambda x: x["G-ENC|micro_f1_14"], "G-ENC micro-F1-14, level a - level b")
    if with_auroc and endpoint_cols:
        I["S|K-ENS3 macro_auroc_endpoint"] = inter(lambda x: x["K-ENS3|macro_auroc_endpoint"],
                                                   "K-ENS3 macro-AUROC (endpoint labels), a - b")
    I["S-gap|G-ENC - LLaVA-Rad micro_f1_14"] = inter(lambda x: x["G-ENC|micro_f1_14"] - x["LLaVA-Rad|micro_f1_14"],
                                                      "(G-ENC - LLaVA-Rad)_a - (G-ENC - LLaVA-Rad)_b")
    I["desc|G-ENC - G1 micro_f1_14"] = inter(lambda x: x["G-ENC|micro_f1_14"] - x["G1|micro_f1_14"], "descriptive")
    for m in reps:
        if m != "G-ENC":
            I[f"desc|{m} micro_f1_14"] = inter(lambda x, m=m: x[f"{m}|micro_f1_14"], "descriptive")
    if with_auroc:
        for m in cls:
            I[f"desc|{m} macro_auroc_9"] = inter(lambda x, m=m: x[f"{m}|macro_auroc_9"], "descriptive")
    out["interactions"] = I
    if split == "val":
        out["note"] = "val preflight (official-validate stratum); LLaVA-Rad slot = G1 (no val generations)"
    return out


def cmd_factor(args) -> int:
    fid = args.factor
    if args.split == "test":
        if not args.test_run or not (args.reason or "").strip():
            raise SystemExit("--split test needs --test-run and --reason")
        want = f"Exp7 planned access T{FACTORS[fid][4]}/17:"
        if not args.reason.startswith(want):
            raise SystemExit(f"reason must start with '{want}'")
        from xraybench.evaluate import guard_split_access

        guard_split_access("test", True, args.reason, experiment="experiment7", analysis="subgroup",
                           model_id="exp7:subgroups:" + fid, seeds=(SEED,))
    elif args.test_run or args.reason:
        raise SystemExit("--test-run / --reason are for --split test only")
    t0 = time.time()
    data = load(args.split)
    thr = {m: val_thresholds(m) for m in FILES["val"]["cls"]} if fid == "S4" else None
    res = run_factor(args.split, fid, data, thr)
    res["seconds"] = round(time.time() - t0, 1)
    from xraybench.exp7_external import safe_aggregate

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{fid}_{args.split}.json").write_text(json.dumps(safe_aggregate(res), indent=1) + "\n")
    I = res.get("interactions", {})
    print(json.dumps({"factor": fid, "split": args.split, "sizes": res["sizes"],
                      **{k: [round(v["point"], 4), round(v["ci_low"], 4), round(v["ci_high"], 4), round(v["p_value"], 4)]
                         for k, v in I.items() if not k.startswith("desc")}}))
    return 0


def cmd_summarize(args) -> int:
    from xraybench.exp7_external import safe_aggregate

    res = {f: json.loads(p.read_text()) for f in FACTORS for p in [args.in_dir / f"{f}_{args.split}.json"] if p.exists()}
    fam: Dict[str, Dict[str, float]] = {"S": {}, "S-gap": {}}
    for f, r in res.items():
        for k, v in r.get("interactions", {}).items():
            tag = k.split("|")[0]
            if tag in fam:
                fam[tag][f"{f}: {k.split('|', 1)[1]}"] = v["p_value"]
    out = {"split": args.split, "factors_present": sorted(res), "holm": {k: holm(v, alpha=0.05) for k, v in fam.items()},
           "n_tests": {k: len(v) for k, v in fam.items()},
           "planned_tests": {"S": 15, "S-gap": 8}}
    args.out.write_text(json.dumps(safe_aggregate(out), indent=1) + "\n")
    print(json.dumps({"n_tests": out["n_tests"], "rejected": {k: [t for t, h in v.items() if h["reject"]]
                                                               for k, v in out["holm"].items()}}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("factor")
    f.add_argument("--split", choices=("val", "test"), required=True)
    f.add_argument("--factor", choices=tuple(FACTORS), required=True)
    f.add_argument("--test-run", action="store_true")
    f.add_argument("--reason", default=None)
    f.add_argument("--out-dir", type=Path, default=E7 / "runs/subgroups/eval")
    s = sub.add_parser("summarize")
    s.add_argument("--split", choices=("val", "test"), required=True)
    s.add_argument("--in-dir", type=Path, default=E7 / "runs/subgroups/eval")
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    return cmd_factor(a) if a.cmd == "factor" else cmd_summarize(a)


if __name__ == "__main__":
    raise SystemExit(main())
