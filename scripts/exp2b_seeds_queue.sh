#!/usr/bin/env bash
# A-2b-SEEDS (experiments/experiment2b/AMENDMENT_SEEDS_2026-12-04.md): train + val for G-ENC and L*,
# seeds 20261016 then 20261017. One GPU job at a time via scripts/gpu_lock.sh. Skip-if-done queues.
set -euo pipefail
cd /home/shravan/Workspace/XRayGpt
PY=/home/shravan/anaconda3/bin/python
for s in ${SEEDS:-20261016 20261017}; do
  echo "== seed $s step1 folds+labels $(date -u +%FT%TZ)"
  XRB_SEED=$s bash scripts/gpu_lock.sh $PY scripts/exp2b_step1.py run --stages folds labels
  echo "== seed $s step2 G-ENC train/generate/select + L* $(date -u +%FT%TZ)"
  XRB_SEED=$s XRB_ARMS=G-ENC bash scripts/gpu_lock.sh $PY scripts/exp2b_step2.py run --stages train generate select lstar
  echo "== seed $s done $(date -u +%FT%TZ)"
done
