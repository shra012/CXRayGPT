#!/usr/bin/env bash
# Experiment 2 Phase 5 (selection): sequential queue (DESIGN.md sections 6, 8, 10; A13, A15, P5-P8).
#
# Generates the 2,500-study val selection subset (A13) for every trained generator run x {ckpt50, ckpt100}
# (P8 continuous greedy decoding, bf16, batch 40), labels each with CheXbert (plus the target_original /
# report_target reference labels of full val), scores CheXbert F1 on the subset with xraybench
# --study-list, evaluates G1-cls / G4-cls full-val macro-AUROC-9 per checkpoint, then applies the A13
# checkpoint rule (higher micro-F1-14, ties -> ckpt100; cls: higher macro-AUROC-9, ties -> ckpt100).
#
# The plan and the queue live in scripts/exp2_pipeline.py (one job at a time; skip-if-done restart;
# GPU jobs wait for an idle GPU and refuse to start while the Phase 4 queue holds its lock; nvidia-smi
# sampled every 10 s, stop above 14,848 MiB; stop on the first failure or a signal). Status lines:
# experiments/experiment2/logs/phase5_selection_queue.status; per-job logs: logs/phase5_selection_<job>.log.
# Val only: nothing here reads the test split. No report text is printed.
#
# Usage:
#   scripts/run_phase5_selection.sh --dry-run                 # print the plan and the exact commands only
#   scripts/run_phase5_selection.sh [--allow-partial] [--without R1|R2|R3]
#   setsid nohup scripts/run_phase5_selection.sh > experiments/experiment2/logs/phase5_selection_queue.log 2>&1 < /dev/null &
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=     # the planner never uses the GPU; each GPU job sets its own device
exec "$PY" scripts/exp2_pipeline.py run --phase phase5_selection "$@"
