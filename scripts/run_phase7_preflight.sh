#!/usr/bin/env bash
# Experiment 2 Phase 7 preflight (VAL ONLY; no test access, nothing is logged in experiments/test_access_log.csv).
#
# Before the one-time test evaluation, runs every new Phase 7 code path on val and writes
# experiments/experiment2/runs/scoring/preflight/PREFLIGHT.json, which run_phase7_test.sh requires (same code
# fingerprint):
#   verify     freeze hashes, run dirs <-> frozen val predictions, access list == ANALYSIS_FREEZE.json (CPU)
#   cls-val    each of the 24 classifier rows x seeds and the 3 C4-lab label models re-predict full val with the
#              Phase 7 inference code; must agree with the predictions/labels written at training time
#   gen-val    G1, G5, G0a, EXT on 16 val-subset studies (load-before-guard reordering; no metric)
#   green-val  GREEN 4-bit on 16 val pairs (first real load of the 7B scorer: VRAM and s/pair; no metric)
#   analysis   both analysis specs on val (classification on full val, report on the val selection subset)
# Same queue rules as Phases 5-6 (one job at a time, idle-GPU wait, nvidia-smi 14,848 MiB stop, stop on failure).
# Status: experiments/experiment2/logs/phase7_preflight_queue.status. Aggregates only.
#
# Usage: scripts/run_phase7_preflight.sh [--dry-run]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
exec "$PY" scripts/exp2_pipeline.py run --phase phase7_preflight "$@"
