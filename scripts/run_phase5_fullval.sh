#!/usr/bin/env bash
# Experiment 2 Phase 5 (full val, inference variants, external checks): sequential queue (DESIGN.md sections 6, 8, 10; A13, A15, P5-P8).
#
# Needs phase5_selection.json. Full-val generation for the selected G1 and G0b checkpoints x 3 seeds
# (skipped under R1, the default; --without R1 restores it), G2+inj x 3 seeds on the val subset, the G5
# RAG grid on G1 seed 20261015 (R2: top-k {3,5} x sentence600), the RAG choice, G5 seeds 2-3 at the
# chosen config, and the G0a / EXT pipeline checks (A15/P5; R3: 200 studies; no metric, no tuning).
#
# The plan and the queue live in scripts/exp2_pipeline.py (one job at a time; skip-if-done restart;
# GPU jobs wait for an idle GPU and refuse to start while the Phase 4 queue holds its lock; nvidia-smi
# sampled every 10 s, stop above 14,848 MiB; stop on the first failure or a signal). Status lines:
# experiments/experiment2/logs/phase5_fullval_queue.status; per-job logs: logs/phase5_fullval_<job>.log.
# Val only: nothing here reads the test split. No report text is printed.
#
# Usage:
#   scripts/run_phase5_fullval.sh --dry-run                 # print the plan and the exact commands only
#   scripts/run_phase5_fullval.sh [--allow-partial] [--without R1|R2|R3]
#   setsid nohup scripts/run_phase5_fullval.sh > experiments/experiment2/logs/phase5_fullval_queue.log 2>&1 < /dev/null &
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=     # the planner never uses the GPU; each GPU job sets its own device
exec "$PY" scripts/exp2_pipeline.py run --phase phase5_fullval "$@"
