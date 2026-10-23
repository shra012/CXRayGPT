#!/usr/bin/env bash
# Experiment 2 Phase 7: the ONE-TIME test evaluation (DESIGN.md section 9; user approval 2026-10-23).
#
# Executes exactly the 53 planned test accesses of experiments/experiment2/ANALYSIS_FREEZE.json, in order:
#   1      test feature cache (Q-Former + ViT tokens, separate test root)
#   2-4    C4-lab test labels per seed (frozen val F1-max thresholds)
#   5-28   classifier test inference: C1, C1-40, C2, C3, C4, C5, G1-cls, G4-cls x 3 seeds (frozen checkpoints)
#   29-51  generation: G1, G0b, G2, G4, G3, G2+inj, G5 (top-3 sentence600, batch 8) x 3 seeds, G0a, EXT (P5)
#   (not accesses, P10(3): CheXbert labels of the references and generations, RadGraph F1, GREEN 4-bit for
#    G1/G0b x 3 seeds, 3-seed merges)
#   52     analysis "P-cls + classification family" (one guarded call)
#   53     analysis "P-rep + report + external families" (one guarded call; joint Holm families)
#   then G-ACCESS (scripts/exp2_pipeline.py g-access -> experiments/experiment2/G_ACCESS.json).
# Every access passes the xraybench guard with --test-run --reason "Exp2 Phase 7 planned access k/53 ..." and is
# appended to experiments/test_access_log.csv.
#
# Refuses to start unless: the executor's access list equals the frozen list entry by entry; every frozen file
# still has its frozen sha256; the access log has no experiment2 row; tracked files are committed; the val
# preflight (run_phase7_preflight.sh) passed with the same code.
# NO AUTOMATIC RETRY: the first failure stops the queue and writes runs/scoring/test/phase7_failure.json. A second
# start is refused unless --resume-approved <deviation id> is given (documented bug + DEVIATIONS.md entry + user
# approval); an access already in the log is repeated only if --rerun-access <n> names it.
#
# Status: experiments/experiment2/logs/phase7_test_queue.status (START/EXIT/FINISH/STOPPED lines; access k/53 on
# START); per-job logs: logs/phase7_test_<job>.log; precheck: runs/scoring/test/precheck.json. Aggregates only.
#
# Usage:
#   scripts/run_phase7_test.sh --dry-run          # job list, equality with the freeze, GPU-h estimate, precheck
#   setsid nohup scripts/run_phase7_test.sh > experiments/experiment2/logs/phase7_test_queue.log 2>&1 < /dev/null &
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
exec "$PY" scripts/exp2_pipeline.py run --phase phase7_test "$@"
