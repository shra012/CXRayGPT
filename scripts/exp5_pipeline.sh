#!/usr/bin/env bash
# Experiment 5 val pipeline step: one generation run = condition manifest -> G-ENC generation (GPU) -> CheXbert
# labels (GPU) -> RadGraph F1 (GPU) -> CPU score. Every GPU step goes through scripts/gpu_lock.sh (via
# experiments/experiment5/runs/gpu_job.sh, which also appends GPU time to the Exp 5 ledger). Outputs are
# git-ignored; nothing prints text.
#
# Usage: scripts/exp5_pipeline.sh <set> <arm> <k> <template> [batch]
#    or: COND=<manifest.csv> NAME=<run name> scripts/exp5_pipeline.sh <set> - - - [batch]   (distractor runs)
set -uo pipefail
cd "$(dirname "$0")/.."
SET=$1; ARM=$2; K=$3; TPL=$4; BS=${5:-${BATCH:-12}}
R=experiments/experiment5/runs; L=experiments/experiment5/logs; J=$R/gpu_job.sh
PY="conda run --no-capture-output -n xrb-llm python"
if [ -z "${COND:-}" ]; then
  NAME=${SET}__${ARM}__k${K}__${TPL}
  COND=$R/conditions/$NAME.csv
  [ -s "$COND" ] || /home/shravan/anaconda3/bin/python scripts/exp5_run.py conditions --set "$SET" --arm "$ARM" --k "$K" --template "$TPL" || exit 1
fi
mkdir -p $R/generations $R/chexbert $R/radgraph $R/eval
if [ ! -s "$R/generations/$NAME.csv" ]; then
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $J "gen_$NAME" "$L/gen_$NAME.log" $PY scripts/exp5_generate.py --run-dir ${RUNDIR:-experiments/experiment2b/runs/step2/G-ENC_seed20261015} \
     --checkpoint ckpt100 --split val --conditions "$COND" --batch-size "$BS" --vram-cap-mib 12288 \
     --out-dir $R/generations --name "$NAME" || { echo "gen failed: $NAME"; exit 1; }
fi
if [ ! -s "$R/chexbert/$NAME.csv" ]; then
  $J "chexbert_$NAME" "$L/chexbert_$NAME.log" conda run --no-capture-output -n xraygpt python scripts/evaluate_predictions.py \
     chexbert-label --predictions "$R/generations/$NAME.csv" --out "$R/chexbert/$NAME.csv" --cache $R/chexbert/chexbert_cache.npz \
     --device cuda || { echo "chexbert failed: $NAME"; exit 1; }
fi
if [ ! -s "$R/radgraph/$NAME.csv.json" ]; then
  $J "radgraph_$NAME" "$L/radgraph_$NAME.log" /home/shravan/venvs/xrb-radgraph/bin/python scripts/evaluate_predictions.py \
     radgraph-score --predictions "$R/generations/$NAME.csv" --split val --reference-column report_target \
     --out "$R/radgraph/$NAME.csv" --device cuda || { echo "radgraph failed: $NAME"; exit 1; }
fi
/home/shravan/anaconda3/bin/python scripts/exp5_eval.py score --set "$SET" --run "$NAME" --cond "$COND"
