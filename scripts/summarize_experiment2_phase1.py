#!/usr/bin/env python3
"""Experiment 2 Phase 1 (CNN baselines): A6 trigger, gate G-CNN and the Phase 1 summary.

VAL ONLY. This script never reads test data: every evaluation goes through
``scripts/evaluate_predictions.py evaluate --split val`` (the xraybench test guard stays
on) and every prediction file is loaded with ``load_classification_predictions`` against
the full val population (11,218 studies).

Outputs (aggregates only; no study-level rows):
  experiments/experiment2/a6_check.json         (subcommand ``a6``)
  experiments/experiment2/phase1_summary.json   (subcommand ``summary``)
Per-run harness results go to ``runs/<run_id>/eval_val.json`` and seed-pooled variant
prediction files to ``experiments/experiment2/predictions/`` (both git-ignored).

  python scripts/summarize_experiment2_phase1.py a6
  python scripts/summarize_experiment2_phase1.py summary
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from xraybench import PRIMARY_LABELS  # noqa: E402
from xraybench.evaluate import (  # noqa: E402
    load_classification_predictions,
    load_manifest,
    select_population,
    sha256_file,
)

EXP2 = REPO_ROOT / "experiments" / "experiment2"
RUNS = EXP2 / "runs"
LOGS = EXP2 / "logs"
PRED_DIR = EXP2 / "predictions"
SEEDS = (20261015, 20261016, 20261017)
N_VAL = 11218

# variant -> (run-id prefix, architecture, image size, benchmark sustained end-to-end img/s)
VARIANTS = {
    "C1": ("c1_densenet121_224", "densenet121", 224, 333.0),
    "C1-40": ("c1_40_densenet121_224", "densenet121", 224, 333.0),
    "C2": ("c2_convnext_tiny_224", "convnext_tiny", 224, 378.0),
    "C1-512": ("c1_512_densenet121_512", "densenet121", 512, 80.0),
}
A6_RUNS = {"a": "a6_prefix50_densenet121_224_seed20261015", "b": "c1_densenet121_224_seed20261015"}
A6_MACRO_THRESHOLD = 0.005
A6_LABEL_THRESHOLD = 0.01

# DESIGN.md section 10, Phase 1 rows (GPU-h central / planning)
PLAN = {
    "A6 (a) + C1 seed 20261015": {"runs": ["a6_a", "C1:20261015"], "central": 1.2, "planning": 1.4},
    "C1 seeds 20261016-17": {"runs": ["C1:20261016", "C1:20261017"], "central": 1.6, "planning": 1.8},
    "C1-40 x 3": {"runs": [f"C1-40:{s}" for s in SEEDS], "central": 1.0, "planning": 1.2},
    "C2 x 3": {"runs": [f"C2:{s}" for s in SEEDS], "central": 2.3, "planning": 2.6},
    "C1-512 x 3": {"runs": [f"C1-512:{s}" for s in SEEDS], "central": 9.7, "planning": 11.1,
                   "dropped": "A17 (2026-10-17, user decision): C1-512 not run"},
}

# nvidia-smi clocks_event_reasons bit masks
REASONS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
           0x80: "hw_power_brake"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_for(variant: str, seed: int) -> str:
    return f"{VARIANTS[variant][0]}_seed{seed}"


# --------------------------------------------------------------------------- harness


def evaluate_val(pred: Path, out: Path, params_out: Path, run_config: Path | None = None) -> dict:
    """xraybench evaluate on VAL (temperature calibration, P1); returns the results JSON."""
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "evaluate_predictions.py"), "evaluate", "--split", "val",
           "--predictions", str(pred), "--calibration", "temperature", "--out", str(out),
           "--params-out", str(params_out)]
    if run_config is not None:
        cmd += ["--run-config", str(run_config)]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"evaluate failed for {pred.name}: {proc.stderr.strip().splitlines()[-1:]}")
    return json.loads(out.read_text())


def eval_run(run_id: str, force: bool = False) -> dict:
    rd = RUNS / run_id
    out = rd / "eval_val.json"
    if out.exists() and not force:
        res = json.loads(out.read_text())
        if res["record"]["evaluation"]["inputs_sha256"].get(str(rd / "val_predictions.csv")) == sha256_file(rd / "val_predictions.csv"):
            return res
    return evaluate_val(rd / "val_predictions.csv", out, rd / "params_val.json", rd / "run_record.json")


def metric_block(res: dict, variant: str = "uncalibrated") -> dict:
    m = res["classification"][variant]["metrics"]
    keep = ["macro_auroc_9", "macro_auroc_14", "macro_auprc_9", "macro_f1_9", "macro_ece_9"]
    out = {k: {kk: m[k][kk] for kk in ("point", "ci_low", "ci_high", "se_boot")} for k in keep if k in m}
    out["per_label_auroc"] = {n: m[f"auroc/{n}"]["point"] for n in sorted({k.split("/", 1)[1] for k in m
                                                                               if k.startswith("auroc/")})}
    return out


def gate_load(pred: Path, manifest, pop) -> dict:
    model_id, per_seed, cov = load_classification_predictions(pred, pop, "val", manifest)
    n_used = {s: int(P.shape[0]) for s, P in per_seed.items()}
    return {"model_id": model_id, "seeds": sorted(per_seed), "n_val_studies_per_seed": n_used,
            "pass": all(v == N_VAL for v in n_used.values()) and len(pop) == N_VAL}


# --------------------------------------------------------------------------- telemetry


def read_monitor(run_id: str) -> dict:
    path = LOGS / f"gpu_monitor_phase1_{run_id}.log"
    if not path.exists():
        return {"available": False}
    rows = []
    with open(path) as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for r in reader:
            try:
                mem = float(r[1].split()[0])
                util = float(r[2].split()[0])
                temp = float(r[3])
                sm = float(r[4].split()[0])
                power = float(r[5].split()[0]) if "N/A" not in r[5] else float("nan")
                reasons = int(r[6].strip(), 16)
            except (IndexError, ValueError):
                continue
            rows.append((mem, util, temp, sm, power, reasons))
    if not rows:
        return {"available": False}
    a = np.array([r[:5] for r in rows])
    reasons = np.array([r[5] for r in rows])
    busy = a[:, 1] >= 50
    out = {
        "available": True,
        "samples": int(len(a)),
        "interval_s": 10,
        "peak_memory_used_mib": float(a[:, 0].max()),
        "max_temperature_c": float(a[:, 2].max()),
        "mean_utilization_busy_pct": float(a[busy, 1].mean()) if busy.any() else float("nan"),
        "sm_clock_busy_mhz": {"median": float(np.median(a[busy, 3])), "min": float(a[busy, 3].min()),
                              "max": float(a[busy, 3].max())} if busy.any() else None,
        "mean_power_busy_w": float(np.nanmean(a[busy, 4])) if busy.any() else float("nan"),
        "throttle_reason_fraction_busy": {name: float(((reasons[busy] & bit) > 0).mean()) if busy.any() else 0.0
                                          for bit, name in REASONS.items()},
    }
    return out


def runner_wall_seconds(run_id: str) -> float | None:
    path = LOGS / f"train_phase1_{run_id}.log"
    if not path.exists():
        return None
    for line in reversed(path.read_text().splitlines()):
        if line.startswith("[runner]") and "wall_s=" in line:
            return float(line.rsplit("wall_s=", 1)[1])
    return None


def run_summary(run_id: str, bench_img_s: float) -> dict:
    rd = RUNS / run_id
    rec = json.loads((rd / "run_record.json").read_text())
    hist = rec["history"]
    imgs = sum(h["train_images"] for h in hist)
    train_s = sum(h["train_seconds"] for h in hist)
    val_s = sum(h["val_seconds"] for h in hist)
    per_epoch = [h["train_img_per_s"] for h in hist]
    wall = runner_wall_seconds(run_id)
    sustained = imgs / train_s if train_s else float("nan")
    return {
        "run_id": run_id,
        "model_id": rec["model_id"],
        "seed": rec["seed"],
        "code_commit": rec["code"]["commit"],
        # trainer at b6f6706 stripped the first character of the first dirty path (fixed later)
        "code_dirty_paths_as_recorded": rec["code"].get("dirty_paths"),
        "code_script_sha256": rec["code"]["script_sha256"],
        "train_subset": {k: v for k, v in rec["subset"].items() if k != "checksums_file"},
        "n_train_studies": rec["data"]["train"]["n_studies"],
        "n_val_studies": rec["data"]["val"]["n_studies"],
        "precision": rec["precision"], "batch_size": rec["batch_size"], "image_size": rec["image_size"],
        "epochs_run": len(hist),
        "best_epoch": rec["best"]["epoch"],
        "early_stopped": len(hist) < rec["selection"]["max_epochs"],
        "best_val_macro_auroc_9_trainer": rec["best"]["val_macro_auroc_9"],
        "val_macro_auroc_9_by_epoch": [round(h["macro_auroc_9"], 4) for h in hist],
        "wall_seconds": wall,
        "gpu_hours": wall / 3600 if wall else None,
        "train_seconds": train_s,
        "val_seconds": val_s,
        "sustained_train_img_per_s": sustained,
        "train_img_per_s_by_epoch": [round(x, 1) for x in per_epoch],
        "benchmark_e2e_img_per_s": bench_img_s,
        "slowdown_vs_benchmark": 1 - sustained / bench_img_s,
        "slowdown_last_vs_first_epoch": 1 - per_epoch[-1] / per_epoch[0] if per_epoch else None,
        "data_wait_fraction": sum(h["train_data_wait_seconds"] for h in hist) / train_s if train_s else None,
        "peak_vram_reserved_mib_torch": rec.get("peak_vram_reserved_mib"),
        "peak_vram_allocated_mib_torch": rec.get("peak_vram_allocated_mib"),
        "gpu_monitor": read_monitor(run_id),
        "val_predictions_sha256": rec["val_predictions"]["sha256"],
        "checkpoint_sha256": rec.get("checkpoint", {}).get("sha256"),
        "test_inference": rec["test_inference"],
    }


# --------------------------------------------------------------------------- commands


def cmd_a6(args) -> int:
    manifest, _ = load_manifest()
    pop, _ = select_population(manifest, "val")
    res, gate = {}, {}
    for key, rid in A6_RUNS.items():
        gate[key] = gate_load(RUNS / rid / "val_predictions.csv", manifest, pop)
        res[key] = eval_run(rid, args.force)
    ma = metric_block(res["a"])
    mb = metric_block(res["b"])
    d_macro = mb["macro_auroc_9"]["point"] - ma["macro_auroc_9"]["point"]
    d_lab = {n: mb["per_label_auroc"][n] - ma["per_label_auroc"][n] for n in PRIMARY_LABELS}
    over = sorted(n for n, d in d_lab.items() if d > A6_LABEL_THRESHOLD)
    triggered = bool(d_macro > A6_MACRO_THRESHOLD or over)
    recs = {k: json.loads((RUNS / rid / "run_record.json").read_text()) for k, rid in A6_RUNS.items()}
    out = {
        "check": "A6 train-subset escalation (protocol A6, amendment A16, DESIGN.md section 7)",
        "created_utc": utc_now(),
        "split": "val (full, 11,218 studies); no test data read",
        "rule": {"macro_auroc_9_delta_gt": A6_MACRO_THRESHOLD, "any_primary_label_auroc_delta_gt": A6_LABEL_THRESHOLD,
                 "delta": "(b) full locked train minus (a) 50% prefix; best-epoch full-val point estimates "
                          "(xraybench evaluate, uncalibrated scores; AUROC is calibration-invariant)"},
        "runs": {k: {"run_id": A6_RUNS[k], "train_subset": recs[k]["subset"] | {"n_studies": recs[k]["data"]["train"]["n_studies"],
                                                                                 "n_patients": recs[k]["data"]["train"]["n_patients"]},
                     "best_epoch": recs[k]["best"]["epoch"], "epochs_run": len(recs[k]["history"]),
                     "code_commit": recs[k]["code"]["commit"],
                     "val_predictions_sha256": recs[k]["val_predictions"]["sha256"],
                     "macro_auroc_9": ma["macro_auroc_9"] if k == "a" else mb["macro_auroc_9"],
                     "macro_auroc_14": (ma if k == "a" else mb)["macro_auroc_14"],
                     "per_label_auroc_9": {n: (ma if k == "a" else mb)["per_label_auroc"][n] for n in PRIMARY_LABELS},
                     "harness_load_check": gate[k]} for k in A6_RUNS},
        "delta_macro_auroc_9": d_macro,
        "delta_per_label_auroc_9": d_lab,
        "delta_macro_auroc_14_informational": mb["macro_auroc_14"]["point"] - ma["macro_auroc_14"]["point"],
        "labels_over_threshold": over,
        "macro_over_threshold": bool(d_macro > A6_MACRO_THRESHOLD),
        "triggered": triggered,
        "decision": ("TRIGGERED: stop Phase 1; escalation (remainder download, cohort rebuild) needs a user decision"
                     if triggered else "not triggered: proceed on locked train (DESIGN.md section 7)"),
    }
    (EXP2 / "a6_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("delta_macro_auroc_9", "labels_over_threshold", "triggered")}, indent=2))
    for n, d in d_lab.items():
        print(f"  {n:28s} {d:+.4f}")
    return 0


def pooled_variant_file(variant: str, run_ids: list[str]) -> Path:
    frames = []
    for rid in run_ids:
        f = pd.read_csv(RUNS / rid / "val_predictions.csv", dtype={"study_id": np.int64})
        f["model_id"] = variant
        frames.append(f)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{variant}_val_seeds{len(run_ids)}.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, float_format="%.6g")
    return path


def cmd_summary(args) -> int:
    manifest, _ = load_manifest()
    pop, _ = select_population(manifest, "val")
    summary = {"phase": "Experiment 2 Phase 1 (CNN baselines)", "created_utc": utc_now(),
               "split": "val only (full val, 11,218 studies / 3,596 patients); no test data read, no test inference",
               "calibration": "temperature per label per seed, fit on full val (P1); AUROC unaffected",
               "bootstrap": "patient cluster bootstrap, B = 2000, seed 20261015 (xraybench defaults)",
               "variants": {}, "runs": {}, "gate_g_cnn": {}}
    a6 = EXP2 / "a6_check.json"
    if a6.exists():
        summary["a6_check"] = {k: json.loads(a6.read_text())[k] for k in
                               ("delta_macro_auroc_9", "labels_over_threshold", "triggered", "decision")}
        summary["status"] = ("A6 triggered; not escalated by user decision (DEVIATIONS.md D-E2-1): all classifiers "
                             "stay on locked train. C1-512 dropped (A17)" if summary["a6_check"]["triggered"]
                             else "A6 not triggered")
    gpu_h = {}
    rid_a = A6_RUNS["a"]
    if (RUNS / rid_a / "run_record.json").exists():
        rs = run_summary(rid_a, 333.0)
        rs["metrics_val"] = metric_block(eval_run(rid_a, args.force))
        summary["runs"]["A6a"] = rs
        summary["gate_g_cnn"][rid_a] = gate_load(RUNS / rid_a / "val_predictions.csv", manifest, pop)
        gpu_h["a6_a"] = rs["gpu_hours"]
    for variant, (_, arch, size, bench) in VARIANTS.items():
        done = [s for s in SEEDS if (RUNS / run_id_for(variant, s) / "run_record.json").exists()
                and "best" in json.loads((RUNS / run_id_for(variant, s) / "run_record.json").read_text())]
        if not done:
            continue
        per_run = {}
        for s in done:
            rid = run_id_for(variant, s)
            rs = run_summary(rid, bench)
            rs["metrics_val"] = metric_block(eval_run(rid, args.force))
            per_run[str(s)] = rs
            summary["gate_g_cnn"][rid] = gate_load(RUNS / rid / "val_predictions.csv", manifest, pop)
            gpu_h[f"{variant}:{s}"] = rs["gpu_hours"]
        summary["runs"][variant] = per_run
        pooled = pooled_variant_file(variant, [run_id_for(variant, s) for s in done])
        summary["gate_g_cnn"][f"{variant} (pooled seeds)"] = gate_load(pooled, manifest, pop)
        res = evaluate_val(pooled, PRED_DIR / f"{variant}_eval_val.json", PRED_DIR / f"{variant}_params_val.json")
        spread = res["classification"]["uncalibrated"]["seed_spread"] or {}
        summary["variants"][variant] = {
            "architecture": arch, "image_size": size, "seeds": done,
            "seed_averaged_val": metric_block(res),
            "seed_averaged_val_calibrated": {k: v for k, v in metric_block(res, "calibrated").items()
                                             if k in ("macro_f1_9", "macro_ece_9")},
            "seed_spread": {k: {kk: spread[k][kk] for kk in ("mean", "sd", "min", "max", "range")}
                            for k in ("macro_auroc_9", "macro_auroc_14") if k in spread},
            "best_epochs": [per_run[str(s)]["best_epoch"] for s in done],
            "gpu_hours_total": sum(per_run[str(s)]["gpu_hours"] or 0 for s in done),
            "pooled_predictions_sha256": sha256_file(pooled),
        }
    plan = {}
    for block, spec in PLAN.items():
        got = [gpu_h.get(r) for r in spec["runs"]]
        plan[block] = {"planned_central": spec["central"], "planned_planning": spec["planning"],
                       "measured": sum(g for g in got if g) if any(got) else None,
                       "runs_complete": sum(1 for g in got if g), "runs_planned": len(spec["runs"]),
                       **({"dropped": spec["dropped"]} if "dropped" in spec else {})}
    summary["gpu_hours_vs_plan"] = plan
    summary["gpu_hours_measured_total"] = sum(g for g in gpu_h.values() if g)
    summary["gate_g_cnn_pass"] = all(v["pass"] for v in summary["gate_g_cnn"].values())
    (EXP2 / "phase1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for v, d in summary["variants"].items():
        m = d["seed_averaged_val"]
        sd = d["seed_spread"].get("macro_auroc_9", {}).get("sd", float("nan"))
        print(f"{v:7s} seeds={len(d['seeds'])} AUROC-9 {m['macro_auroc_9']['point']:.4f} "
              f"[{m['macro_auroc_9']['ci_low']:.4f}, {m['macro_auroc_9']['ci_high']:.4f}] SD {sd:.4f} | "
              f"AUROC-14 {m['macro_auroc_14']['point']:.4f} | GPU-h {d['gpu_hours_total']:.2f}")
    print("G-CNN pass:", summary["gate_g_cnn_pass"], "| measured GPU-h:", round(summary["gpu_hours_measured_total"], 2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("a6", "summary"))
    ap.add_argument("--force", action="store_true", help="re-run the harness even if eval_val.json is current")
    args = ap.parse_args(argv)
    return cmd_a6(args) if args.cmd == "a6" else cmd_summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
