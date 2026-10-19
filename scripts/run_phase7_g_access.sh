#!/usr/bin/env bash
# Experiment 2 gate G-ACCESS (DESIGN.md section 9.5). Run ONLY AFTER every Phase 7 test access, including
# both evaluations. Verifies the experiment2 rows of experiments/test_access_log.csv against the planned
# 53-entry list (scripts/run_phase7_test_plan.sh) and writes experiments/experiment2/G_ACCESS.json
# {"gate":"G-ACCESS","passed":true,"planned":53,"logged":53,...}. Refuses and writes nothing if the counts
# or per-kind counts differ; never overwrites an existing record. Reads log metadata only (no test data).
#
# Usage: scripts/run_phase7_g_access.sh [--log <csv>] [--out <json>]
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
exec "$PY" scripts/exp2_pipeline.py g-access "$@"
