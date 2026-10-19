#!/usr/bin/env bash
# Experiment 2 Phase 7: PRINT the planned test-access list (DESIGN.md section 9; P6(9)). Nothing is run,
# nothing reads the test split, and no access is logged. The list length must equal the planned count
# (1 cache + 3 C4-lab label sets + 8 classification rows x 3 seeds + 7 report rows x 3 seeds + G0a + EXT
# + 2 evaluations = 53); the script exits non-zero otherwise. It also prints how many experiment2 rows
# experiments/test_access_log.csv already holds (must be 0 before Phase 7).
#
# Usage: scripts/run_phase7_test_plan.sh [--json <path>]
# After Phase 7: scripts/run_phase7_g_access.sh writes the G-ACCESS record (separate command).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
exec "$PY" scripts/exp2_pipeline.py test-plan "$@"
