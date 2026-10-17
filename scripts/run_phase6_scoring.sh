#!/usr/bin/env bash
# Experiment 2 Phase 6 (val scoring, MDD, G-FREEZE): sequential queue (DESIGN.md sections 6, 8, 10; A13, A15, P5-P8).
#
# RadGraph F1 (model radgraph, partial reward primary) on every val generation set; per-model
# 3-seed merges and val-subset evaluation (CheXbert micro-F1-14 primary, macro-F1-14, F1-5, RadGraph F1;
# report_target CheXbert reference as sensitivity); G1-cls / G4-cls val params; MDDs for P-cls and P-rep
# (alpha 0.025, projected to the test patient structure) and planning MDDs for the ablation families;
# results/experiment2/mdd.json; the G-FREEZE record (experiments/experiment2/ANALYSIS_FREEZE.{json,md},
# to be reviewed and committed by hand before any test access). No GREEN on val (DESIGN section 10).
#
# The plan and the queue live in scripts/exp2_pipeline.py (one job at a time; skip-if-done restart;
# GPU jobs wait for an idle GPU and refuse to start while the Phase 4 queue holds its lock; nvidia-smi
# sampled every 10 s, stop above 14,848 MiB; stop on the first failure or a signal). Status lines:
# experiments/experiment2/logs/phase6_scoring_queue.status; per-job logs: logs/phase6_scoring_<job>.log.
# Val only: nothing here reads the test split. No report text is printed.
#
# Usage:
#   scripts/run_phase6_scoring.sh --dry-run                 # print the plan and the exact commands only
#   scripts/run_phase6_scoring.sh [--allow-partial] [--without R1|R2|R3]
#   setsid nohup scripts/run_phase6_scoring.sh > experiments/experiment2/logs/phase6_scoring_queue.log 2>&1 < /dev/null &
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=     # the planner never uses the GPU; each GPU job sets its own device
exec "$PY" scripts/exp2_pipeline.py run --phase phase6_scoring "$@"
