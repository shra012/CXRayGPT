#!/usr/bin/env python3
"""Experiment 2 Phase 3 (cached-feature classifiers): gate G-LAB and the Phase 3 summary.

VAL ONLY for the evaluated rows (C3, C4, C4-lab full, C5): every evaluation goes through
``scripts/evaluate_predictions.py evaluate --split val`` (test guard on), on full val. The
out-of-fold (OOF) label quality uses the C4-lab fold models' predictions on the generator
train set against the U-Zero train labels (train data; no val/test involved).

Gate G-LAB (DESIGN.md section 10, A14), per seed:
  * ``runs/c4lab_labels_seed<s>/label_manifest.json`` exists and every listed hash verifies
    (``verify_label_manifest``): cross-fitted training labels (35,106 OOF rows), val labels and
    the full model's val-fit params (P1 temperature, then F1-max thresholds on full val);
  * each OOF row comes from the fold model that excluded its patients (checked at assembly);
  * no non-smoke generator run exists, and the manifests predate any generator run record.

Output (aggregates only): ``experiments/experiment2/phase3_summary.json``.

  python scripts/summarize_experiment2_phase3.py
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from xraybench import LABEL_COLUMNS, LABELS, PRIMARY_LABELS, PROB_COLUMNS  # noqa: E402
from xraybench.cached_classifiers import CROSSFIT_K, PRED_COLUMNS, verify_label_manifest  # noqa: E402
from xraybench.evaluate import load_manifest, select_population, sha256_file  # noqa: E402
import summarize_experiment2_phase1 as p1  # noqa: E402

EXP2 = REPO_ROOT / "experiments" / "experiment2"
RUNS = EXP2 / "runs"
LOGS = EXP2 / "logs"
PRED_DIR = EXP2 / "predictions"
SEEDS = (20261015, 20261016, 20261017)
GEN_CSV = EXP2 / "subsets" / "generator_train_40pct.csv"

# variant -> (run id for a seed, runner log tag for a seed or None if logged per crossfit job)
VARIANTS = {
    "C4-lab": (lambda s: f"c4lab_seed{s}_full", None),
    "C3": (lambda s: f"c3_seed{s}", lambda s: f"phase3_c3_seed{s}"),
    "C4": (lambda s: f"c4_seed{s}", lambda s: f"phase3_c4_seed{s}"),
    "C5": (lambda s: f"c5_seed{s}", lambda s: f"phase3_c5_seed{s}"),
}
# DESIGN.md section 10 Phase 3 rows (GPU-h central / planning)
PLAN = {"C4-lab x 3 + 15 fold models; C3, C4 x 3": (1.5, 2.0), "C5 x 3 (incl. ViT-token cache)": (1.1, 1.4)}
I9 = [LABELS.index(n) for n in PRIMARY_LABELS]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def runner_wall(tag: str) -> float | None:
    """Wall seconds of a gpu_job.sh run (successful attempt; a failed first try is in *_retry)."""
    best = None
    for name in (f"{tag}_retry.log", f"{tag}.log"):
        path = LOGS / name
        if path.exists():
            for line in reversed(path.read_text().splitlines()):
                if line.startswith("[runner]") and "wall_s=" in line:
                    best = (best or 0.0) + float(line.rsplit("wall_s=", 1)[1])
                    break
    return best


def monitor(tag: str) -> dict:
    path = LOGS / f"gpu_monitor_{tag}.log"
    if not path.exists():
        return {"available": False}
    rows = []
    with open(path) as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for r in reader:
            try:
                rows.append((float(r[1].split()[0]), float(r[2].split()[0]), float(r[3]), float(r[4].split()[0]),
                             int(r[6].strip(), 16)))
            except (IndexError, ValueError):
                continue
    if not rows:
        return {"available": False}
    busy = [r for r in rows if r[1] >= 50]
    frac = (lambda bit: sum(1 for r in busy if r[4] & bit) / len(busy)) if busy else (lambda bit: None)
    return {"available": True, "samples": len(rows), "interval_s": 10, "peak_memory_used_mib": max(r[0] for r in rows),
            "max_temperature_c": max(r[2] for r in rows),
            "median_sm_clock_busy_mhz": st.median(r[3] for r in busy) if busy else None,
            "mean_utilization_busy_pct": st.mean(r[1] for r in busy) if busy else None,
            "throttle_reason_fraction_busy": {n: frac(b) for b, n in p1.REASONS.items()}}


def run_block(run_id: str, tag: str | None, manifest, pop, force: bool) -> dict:
    rd = RUNS / run_id
    rec = json.loads((rd / "run_record.json").read_text())
    res = p1.eval_run(run_id, force)
    hist = rec["history"]
    wall = runner_wall(tag) if tag else None
    return {"run_id": run_id, "model_id": rec["model_id"], "seed": rec["seed"], "code_commit": rec["code"]["commit"],
            "code_dirty": rec["code"].get("dirty"), "n_train_studies": rec["subset"]["n_train_studies"],
            "train_subset": rec["subset"]["type"], "precision": rec["precision"], "batch_size": rec["batch_size"],
            "epochs_run": len(hist), "max_epochs": rec["selection"]["max_epochs"], "best_epoch": rec["best"]["epoch"],
            "best_val_macro_auroc_9_trainer": rec["best"]["val_macro_auroc_9"],
            "train_seconds": sum(h["train_seconds"] for h in hist),
            "wall_seconds": wall, "gpu_hours": wall / 3600 if wall else None,
            "peak_vram_torch": rec.get("peak_vram"), "gpu_monitor": monitor(tag) if tag else None,
            "metrics_val": p1.metric_block(res), "harness_load_check": p1.gate_load(rd / "val_predictions.csv", manifest, pop),
            "val_predictions_sha256": rec["val_predictions"]["sha256"], "checkpoint_sha256": rec["checkpoint"]["sha256"],
            "test_inference": rec["test_inference"]}


def label_quality(ref: np.ndarray, binary: np.ndarray) -> dict:
    """Aggregate agreement of binarised predicted labels with U-Zero reference labels."""
    tp = (ref & binary).sum(0); fp = (~ref & binary).sum(0); fn = (ref & ~binary).sum(0)
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    return {"micro_f1_14": float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())),
            "macro_f1_9": float(np.nanmean(f1[I9])), "macro_f1_14": float(np.nanmean(f1)),
            "mean_positive_labels_pred": float(binary.sum(1).mean()), "mean_positive_labels_ref": float(ref.sum(1).mean()),
            "share_studies_none_predicted": float((binary.sum(1) == 0).mean())}


def oof_quality(seed: int, frame: pd.DataFrame) -> dict:
    gen = pd.read_csv(GEN_CSV, usecols=["study_id", "cv_fold"], dtype={"study_id": str})
    parts, per_fold = [], {}
    for k in range(1, CROSSFIT_K + 1):
        rd = RUNS / f"c4lab_seed{seed}_fold{k}"
        f = pd.read_csv(rd / "fold_predictions.csv", dtype={"study_id": str})
        parts.append(f)
        rec = json.loads((rd / "run_record.json").read_text())
        per_fold[str(k)] = {"run_id": rec["run_id"], "n_train_studies": rec["subset"]["n_train_studies"],
                            "n_predicted_studies": len(f), "best_epoch": rec["best"]["epoch"],
                            "epochs_run": len(rec["history"]),
                            "val_macro_auroc_9": rec["best"]["val_macro_auroc_9"]}
    oof = pd.concat(parts, ignore_index=True)
    assert len(oof) == len(gen) and set(oof["study_id"]) == set(gen["study_id"]), "OOF rows do not cover the generator set"
    lab = frame.set_index("study_id").loc[oof["study_id"], list(LABEL_COLUMNS)].to_numpy().astype(int)
    P = oof[list(PROB_COLUMNS)].to_numpy()
    au = [roc_auc_score(lab[:, j], P[:, j]) if 0 < lab[:, j].sum() < len(lab) else np.nan for j in range(len(LABELS))]
    labels_dir = RUNS / f"c4lab_labels_seed{seed}"
    tr = pd.read_csv(labels_dir / "crossfit_train_labels.csv", dtype={"study_id": str})
    ref_tr = frame.set_index("study_id").loc[tr["study_id"], list(LABEL_COLUMNS)].to_numpy().astype(bool)
    va = pd.read_csv(labels_dir / "val_labels.csv", dtype={"study_id": str})
    ref_va = frame.set_index("study_id").loc[va["study_id"], list(LABEL_COLUMNS)].to_numpy().astype(bool)
    return {"n_oof_rows": int(len(oof)), "folds": per_fold,
            "oof_macro_auroc_9_pooled": float(np.nanmean([au[j] for j in I9])),
            "oof_macro_auroc_14_pooled": float(np.nanmean(au)),
            "oof_per_label_auroc": {n: float(a) for n, a in zip(LABELS, au)},
            "binarised_train_oof_vs_uzero": label_quality(ref_tr, tr[list(PRED_COLUMNS)].to_numpy().astype(bool)),
            "binarised_val_full_model_vs_uzero": label_quality(ref_va, va[list(PRED_COLUMNS)].to_numpy().astype(bool))}


def g_lab(seed: int) -> dict:
    d = RUNS / f"c4lab_labels_seed{seed}"
    out = {"labels_dir": str(d.relative_to(REPO_ROOT)), "pass": False}
    if not (d / "label_manifest.json").exists():
        out["error"] = "label_manifest.json missing"
        return out
    try:
        rec = verify_label_manifest(d)
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        return out
    out.update(manifest_sha256=sha256_file(d / "label_manifest.json"),
               files={k: v["sha256"] for k, v in rec["files"].items()}, checks=rec["checks"],
               manifest_mtime_utc=datetime.fromtimestamp((d / "label_manifest.json").stat().st_mtime, timezone.utc)
               .strftime("%Y-%m-%dT%H:%M:%SZ"), pass_hashes=True)
    out["pass"] = True
    return out


def generator_runs() -> list:
    """Non-smoke generator run records anywhere under runs/ (G-LAB requires none yet)."""
    found = []
    for rec_path in RUNS.rglob("run_record.json"):
        try:
            rec = json.loads(rec_path.read_text())
        except json.JSONDecodeError:
            continue
        variant = str(rec.get("variant") or rec.get("model", {}).get("variant") or "")
        if variant.startswith("G") and not rec.get("smoke") and "smoke" not in str(rec.get("run_id", "")):
            found.append(str(rec_path.relative_to(REPO_ROOT)))
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    manifest, _ = load_manifest()
    pop, _ = select_population(manifest, "val")
    frame = manifest.copy()
    frame["study_id"] = frame["study_id"].astype(str)
    out = {"phase": "Experiment 2 Phase 3 (cached-feature classifiers)", "created_utc": utc_now(),
           "split": "val only for evaluated rows (full val, 11,218 studies); OOF quality on the generator train set "
                    "(train labels); no test data read",
           "calibration": "temperature per label per seed on full val (P1); thresholds F1-max after calibration",
           "bootstrap": "patient cluster bootstrap, B = 2000, seed 20261015 (xraybench defaults)",
           "variants": {}, "runs": {}, "g_lab": {}, "c4lab_crossfit": {}}
    gpu = {}
    for variant, (rid_fn, tag_fn) in VARIANTS.items():
        done = [s for s in SEEDS if (RUNS / rid_fn(s) / "params.json").exists()]
        if not done:
            continue
        per = {}
        for s in done:
            per[str(s)] = run_block(rid_fn(s), tag_fn(s) if tag_fn else None, manifest, pop, args.force)
            if tag_fn:
                gpu[f"{variant}:{s}"] = per[str(s)]["gpu_hours"]
        out["runs"][variant] = per
        pooled = p1.pooled_variant_file(variant, [rid_fn(s) for s in done])
        res = p1.evaluate_val(pooled, PRED_DIR / f"{variant}_eval_val.json", PRED_DIR / f"{variant}_params_val.json")
        spread = res["classification"]["uncalibrated"]["seed_spread"] or {}
        out["variants"][variant] = {
            "seeds": done, "seed_averaged_val": p1.metric_block(res),
            "seed_spread": {k: {kk: spread[k][kk] for kk in ("mean", "sd", "min", "max", "range")}
                            for k in ("macro_auroc_9", "macro_auroc_14") if k in spread},
            "best_epochs": [per[str(s)]["best_epoch"] for s in done],
            "epochs_run": [per[str(s)]["epochs_run"] for s in done],
            "pooled_predictions_sha256": sha256_file(pooled),
            "harness_load_check_pooled": p1.gate_load(pooled, manifest, pop)}
    for s in SEEDS:
        if (RUNS / f"c4lab_labels_seed{s}" / "label_manifest.json").exists() and all(
                (RUNS / f"c4lab_seed{s}_fold{k}" / "fold_predictions.csv").exists() for k in range(1, CROSSFIT_K + 1)):
            out["c4lab_crossfit"][str(s)] = oof_quality(s, frame)
            tag = f"phase3_c4lab_crossfit_seed{s}"
            w = runner_wall(tag)
            out["c4lab_crossfit"][str(s)].update(wall_seconds=w, gpu_hours=w / 3600 if w else None, gpu_monitor=monitor(tag))
            gpu[f"C4-lab crossfit+full:{s}"] = w / 3600 if w else None
        out["g_lab"][str(s)] = g_lab(s)
    for tag in ("phase3_vitcache_train", "phase3_vitcache_val"):
        w = runner_wall(tag)
        if w:
            gpu[tag] = w / 3600
            out.setdefault("vit_cache", {})[tag] = {"wall_seconds": w, "gpu_monitor": monitor(tag)}
    gens = generator_runs()
    out["g_lab_summary"] = {"all_seeds_pass": all(v["pass"] for v in out["g_lab"].values()) and len(out["g_lab"]) == 3,
                            "non_smoke_generator_runs_found": gens, "no_generator_training_yet": not gens}
    out["g_lab_summary"]["pass"] = out["g_lab_summary"]["all_seeds_pass"] and not gens
    out["gate_harness_load_pass"] = all(r["harness_load_check"]["pass"] for v in out["runs"].values() for r in v.values())
    out["gpu_hours"] = gpu
    out["gpu_hours_total"] = sum(v for v in gpu.values() if v)
    out["plan_gpu_hours_central_planning"] = PLAN
    (EXP2 / "phase3_summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    for v, d in out["variants"].items():
        m = d["seed_averaged_val"]["macro_auroc_9"]
        sd = d["seed_spread"].get("macro_auroc_9", {}).get("sd", float("nan"))
        print(f"{v:7s} seeds={len(d['seeds'])} AUROC-9 {m['point']:.4f} [{m['ci_low']:.4f}, {m['ci_high']:.4f}] SD {sd:.4f}")
    for s, d in out["c4lab_crossfit"].items():
        print(f"C4-lab seed {s}: OOF macro-AUROC-9 {d['oof_macro_auroc_9_pooled']:.4f}")
    print("G-LAB pass:", out["g_lab_summary"]["pass"], "| GPU-h:", round(out["gpu_hours_total"], 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
