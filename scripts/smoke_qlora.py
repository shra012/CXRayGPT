#!/usr/bin/env python3
"""G-SMOKE (DESIGN.md section 10, Phase 2; binding gate): QLoRA pipeline smoke run.

Procedure (run by the main session once the GPU is free; env xrb-llm)::

  0. preflight: GPU visible and (nearly) idle; train + val Q-Former feature caches present
     (``--build-cache`` builds them first with ``cache_visual_features.py``: this is the Phase 2
     "train+val feature cache" row and also measures ViT/Q-Former throughput);
  1. start ``nvidia-smi`` logging every 5 s (memory, utilisation, temperature, power, SM clock);
  2. >= 30 min sustained **G1** training on generator-train samples
     (``train_generator.py --variant G1 --smoke --max-minutes 35``; prompt labels from the
     U-Zero reference labels because C4-lab labels exist only after Phase 3: pipeline only);
  3. 200 val-subset generations from the smoke checkpoint (greedy, 160 new tokens, batch
     ``--gen-batch``);
  4. summary ``smoke_summary.json``: sustained trained-token rate *r*, generation rate *g*,
     peak VRAM (nvidia-smi and torch), loss finite/decreasing, and the G-SMOKE re-costing
     (generator training 53.2 h x 500 / r; generation-dependent items x 300 / g; all other
     items at their planning values) with the go / go-with-R1-R3 / stop decision inputs.

No metric is computed on the generated text (pipeline check). Nothing is printed from
reports. ``--dry-run`` prints the commands without running anything.

Example::

  CUDA_VISIBLE_DEVICES=0 python scripts/smoke_qlora.py --micro-batch 4 --build-cache
  python scripts/smoke_qlora.py --summarize-only --out-dir experiments/experiment2/runs/smoke_<stamp>
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNS = REPO_ROOT / "experiments" / "experiment2" / "runs"
VRAM_LIMIT_GIB = 14.5
# DESIGN.md section 10 phase subtotals (planning column) used by the re-costing rule.
PLANNING = {"phase1_cnn": 18.1, "phase2": 3.2, "phase3_cached": 3.4, "phase6_scoring": 3.9,
            "phase7_scoring": 3.9, "phase7_green": 11.7}
GENERATION_CENTRAL_AT_G300 = {"phase5_val_generation": 20.1, "phase7_generation": 8.9}
GEN_TRAINING_CENTRAL_AT_R500 = 53.2
REDUCTIONS_AT_G300 = {"R1": 6.9, "R2": 1.5, "R3": 0.1}
BUDGET = 150.0


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def recost(r: float, g: float) -> Dict[str, object]:
    """G-SMOKE re-costing rule (DESIGN.md section 10)."""
    gen_train = GEN_TRAINING_CENTRAL_AT_R500 * 500.0 / r
    gen_items = {k: v * 300.0 / g for k, v in GENERATION_CENTRAL_AT_G300.items()}
    total = gen_train + sum(gen_items.values()) + sum(PLANNING.values())
    reductions = {k: v * 300.0 / g for k, v in REDUCTIONS_AT_G300.items()}
    after = total - sum(reductions.values())
    decision = "go" if total <= BUDGET else ("go_with_R1-R3" if after <= BUDGET else "stop_and_ask_user")
    return {"r_trained_tokens_per_s": r, "g_new_tokens_per_s": g, "generator_training_h": gen_train,
            "generation_items_h": gen_items, "other_items_planning_h": PLANNING, "total_h": total,
            "reductions_h": reductions, "total_after_R1_R3_h": after, "budget_h": BUDGET, "decision": decision,
            "note": "A6 escalation, if triggered at G-A6, is not included and must be added by hand"}


def parse_smi(path: Path) -> Dict[str, object]:
    used, util, temp, power = [], [], [], []
    if not path.exists():
        return {"samples": 0}
    with open(path) as fh:
        for row in csv.reader(fh):
            try:
                used.append(float(row[1]))
                util.append(float(row[3]))
                temp.append(float(row[4]))
                power.append(float(row[5]))
            except (IndexError, ValueError):
                continue
    if not used:
        return {"samples": 0}
    return {"samples": len(used), "interval_s": 5, "peak_memory_used_mib": max(used),
            "peak_memory_used_gib": max(used) / 1024, "mean_util_pct": sum(util) / len(util),
            "max_temp_c": max(temp), "mean_power_w": sum(power) / len(power)}


def run(cmd: List[str], log: Path, dry: bool) -> int:
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry:
        return 0
    with open(log, "a") as fh:
        return subprocess.run(cmd, cwd=REPO_ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode


def summarize(out_dir: Path) -> Dict[str, object]:
    train_rec = json.loads(next(out_dir.glob("train/*/run_record.json")).read_text())
    gen_json = sorted((out_dir / "generations").glob("*.json"))
    gen_rec = json.loads(gen_json[-1].read_text()) if gen_json else {}
    smi = parse_smi(out_dir / "nvidia_smi.csv")
    r = train_rec.get("throughput", {}).get("trained_tokens_per_s_r")
    g = gen_rec.get("new_tokens_per_s_g")
    lt = train_rec.get("loss_trend", {})
    minutes = (train_rec.get("throughput", {}).get("train_seconds") or 0) / 60
    peak_torch = max((train_rec.get("peak_vram") or {}).get("reserved_mib", 0),
                     (gen_rec.get("peak_vram") or {}).get("reserved_mib", 0)) / 1024
    peak = max(smi.get("peak_memory_used_gib", 0), peak_torch)
    checks = {
        "sustained_training_minutes": minutes, "sustained_at_least_30_min": minutes >= 30,
        "n_generations": gen_rec.get("aggregates", {}).get("n"), "generations_200": gen_rec.get("aggregates", {}).get("n") == 200,
        "peak_vram_gib": peak, "peak_vram_ok": peak <= VRAM_LIMIT_GIB,
        "loss_all_finite": lt.get("all_finite"), "loss_decreasing": (lt.get("last_decile_mean") or 1e9) < (lt.get("first_decile_mean") or -1e9),
        "loss_first_decile": lt.get("first_decile_mean"), "loss_last_decile": lt.get("last_decile_mean"),
        "empty_output_rate": gen_rec.get("aggregates", {}).get("empty_output_rate"),
    }
    summary = {"gate": "G-SMOKE", "created_utc": stamp(), "train_run": train_rec.get("run_id"),
               "micro_batch": train_rec.get("micro_batch"), "gen_batch": (gen_rec.get("decoding") or {}).get("batch_size"),
               "checks": checks, "nvidia_smi": smi, "torch_peak_gib": peak_torch,
               "throughput_train": train_rec.get("throughput"),
               "generation": {k: gen_rec.get(k) for k in ("new_tokens_per_s_g", "seconds_per_study", "aggregates")},
               "recost": recost(r, g) if r and g else None,
               "all_checks_pass": all(checks[k] for k in ("sustained_at_least_30_min", "generations_200", "peak_vram_ok",
                                                          "loss_all_finite", "loss_decreasing"))}
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({"checks": checks, "recost": summary["recost"]}, indent=2, default=str))
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=None, help="default runs/smoke_<stamp>")
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--train-minutes", type=float, default=35.0, help=">= 30 (DESIGN: >= 30 min sustained)")
    p.add_argument("--gen-n", type=int, default=200)
    p.add_argument("--gen-batch", type=int, default=16)
    p.add_argument("--build-cache", action="store_true", help="build the train+val Q-Former caches first")
    p.add_argument("--cache-batch", type=int, default=32)
    p.add_argument("--allow-busy-gpu", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.train_minutes < 30:
        raise SystemExit("G-SMOKE needs >= 30 min of sustained training")
    out = args.out_dir or (RUNS / f"smoke_{stamp()}")
    if args.summarize_only:
        summarize(out)
        return 0
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        if q.returncode != 0:
            raise SystemExit("nvidia-smi failed: no GPU visible")
        busy = float(q.stdout.split()[0])
        if busy > 1024 and not args.allow_busy_gpu:
            raise SystemExit(f"GPU already has {busy:.0f} MiB in use; G-SMOKE needs the GPU to itself "
                             "(--allow-busy-gpu to override)")
    log = out / "smoke.log"
    if args.build_cache:
        rc = run([PY, "scripts/cache_visual_features.py", "--split", "train", "--split", "val", "--kinds", "qformer",
                  "--batch-size", str(args.cache_batch)], log, args.dry_run)
        if rc:
            raise SystemExit(f"feature caching failed (see {log})")
    smi_cmd = ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu,"
               "power.draw,clocks.sm", "--format=csv,noheader,nounits", "-l", "5"]
    print("$ " + " ".join(smi_cmd) + f" > {out / 'nvidia_smi.csv'} &", flush=True)
    smi = None
    if not args.dry_run:
        smi = subprocess.Popen(smi_cmd, stdout=open(out / "nvidia_smi.csv", "w"), stderr=subprocess.DEVNULL)
    try:
        run_id = f"smoke_G1_seed{args.seed}_{stamp()}"
        rc = run([PY, "scripts/train_generator.py", "--variant", "G1", "--seed", str(args.seed), "--smoke",
                  "--smoke-label-source", "manifest_uzero", "--max-minutes", str(args.train_minutes),
                  "--micro-batch", str(args.micro_batch), "--runs-dir", str(out / "train"), "--run-id", run_id,
                  "--purpose", "G-SMOKE pipeline/throughput check (DESIGN section 10)"], log, args.dry_run)
        if rc:
            raise SystemExit(f"smoke training failed (exit {rc}; see {log})")
        ckpt_tag = "<smoke_stepN>"
        if not args.dry_run:
            rec = json.loads((out / "train" / run_id / "run_record.json").read_text())
            ckpt_tag = rec["checkpoints"][-1]["tag"]
        rc = run([PY, "scripts/generate_reports.py", "--source", "trained", "--run-dir", str(out / "train" / run_id),
                  "--checkpoint", ckpt_tag, "--smoke", "--smoke-label-source", "manifest_uzero", "--split", "val",
                  "--limit", str(args.gen_n), "--batch-size", str(args.gen_batch),
                  "--out-dir", str(out / "generations")], log, args.dry_run)
        if rc:
            raise SystemExit(f"smoke generation failed (exit {rc}; see {log})")
    finally:
        if smi is not None:
            time.sleep(6)
            smi.terminate()
    if not args.dry_run:
        summarize(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
