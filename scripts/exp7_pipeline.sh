#!/usr/bin/env bash
# Experiment 7 image pipeline (val only here): caches -> classifiers -> end-to-end labels -> condition
# manifests -> G-ENC / G1 / L* generation -> CheXbert labels. Every GPU step goes through
# scripts/gpu_lock.sh (one GPU job machine-wide). Outputs are git-ignored; no text is printed.
#
# Usage: scripts/exp7_pipeline.sh <run_dir> <realised.csv> <studies.csv> <cache_tag> [external args...]
#   external args (format checks / external accesses) are passed to every exp7_worker step, e.g.
#   --external iu --external-manifest <m> --external-kind format_check --external-reason "<why>"
# Env: SYSTEMS (default "G-ENC G1 Lstar"), CLS_SEEDS (default "20261015 20261016 20261017"), LLAVA=1 to add LLaVA-Rad.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1; REAL=$2; STUDIES=$3; TAG=$4; shift 4
EXT=("$@")
SYSTEMS=${SYSTEMS:-"G-ENC G1 Lstar"}
CLS_SEEDS=${CLS_SEEDS:-"20261015 20261016 20261017"}
CACHE=data/cache/exp7/$TAG
mkdir -p "$RUN"/{classifiers,conditions,generations,chexbert} "$CACHE"
# Exp 3 sets this allocator option for every xrb-llm GPU job (not for the xraygpt env, P12)
PY="env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True conda run --no-capture-output -n xrb-llm python"
W=scripts/exp7_worker.py
gpu() { echo "[exp7] $(date -u +%H:%M:%S) $*" | cut -c1-220; scripts/gpu_lock.sh "$@"; }
have() { [ -s "$1" ]; }

have "$CACHE/eva/meta.json" && grep -q '"complete": true' "$CACHE/eva/meta.json" || \
  gpu $PY $W exp3 "${EXT[@]}" cache-perturbed --split val --perturbations "$REAL" --out "$CACHE/eva" --batch-size 32
have "$CACHE/raddino.json" || \
  gpu $PY $W armE "${EXT[@]}" cache-raddino --split val --realised "$REAL" --out "$CACHE/raddino" --record "$CACHE/raddino.json"
for s in $CLS_SEEDS; do
  have "$RUN/classifiers/C2_seed$s.csv" || gpu $PY $W armE "${EXT[@]}" classify --split val --model C2 --seed $s \
      --realised "$REAL" --studies "$STUDIES" --out "$RUN/classifiers/C2_seed$s.csv"
  have "$RUN/classifiers/K-RAD_seed$s.csv" || gpu $PY $W armE "${EXT[@]}" classify --split val --model K-RAD --seed $s \
      --realised "$REAL" --studies "$STUDIES" --perturbed-cache "$CACHE/raddino" --out "$RUN/classifiers/K-RAD_seed$s.csv"
  have "$RUN/classifiers/C1_seed$s.csv" || gpu $PY $W exp3 "${EXT[@]}" classify --split val --model C1 --seed $s \
      --run-dir experiments/experiment2/runs/c1_densenet121_224_seed$s --realised "$REAL" --studies "$STUDIES" \
      --out "$RUN/classifiers/C1_seed$s.csv"
done
have "$RUN/classifiers/C4-lab_seed20261015.csv" || gpu $PY $W exp3 "${EXT[@]}" classify --split val --model C4-lab \
    --seed 20261015 --run-dir experiments/experiment2/runs/c4lab_seed20261015_full --realised "$REAL" \
    --studies "$STUDIES" --perturbed-cache "$CACHE/eva" --out "$RUN/classifiers/C4-lab_seed20261015.csv"
if [ "$(echo $CLS_SEEDS | wc -w)" = 3 ] && ! have "$RUN/classifiers/K-ENS3_seeds3.csv"; then
  m() { echo "$1=$(for s in $CLS_SEEDS; do printf '%s,' "$RUN/classifiers/$1_seed$s.csv"; done | sed 's/,$//')"; }
  $PY $W armE ensemble --split val --member "$(m C2)" --member "$(m C1)" --member "$(m K-RAD)" \
      --out "$RUN/classifiers/K-ENS3_seeds3.csv"
fi
C0=(); [ "$(wc -l < "$STUDIES")" -gt 1 ] && C0=(--with-c0)
$PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C2_seed20261015.csv" --model G-ENC "${C0[@]}" --out "$RUN/conditions/G-ENC.csv"
$PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C4-lab_seed20261015.csv" --model G1 "${C0[@]}" --out "$RUN/conditions/G1.csv"
$PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C2_seed20261015.csv" --model G3 "${C0[@]}" --out "$RUN/conditions/Lstar.csv"
for sys in $SYSTEMS; do
  out=$RUN/generations/$sys.csv
  if ! have "$out"; then
    case $sys in
      G-ENC) gpu $PY $W gen-genc "${EXT[@]}" --run-dir experiments/experiment2b/runs/step2/G-ENC_seed20261015 \
               --checkpoint ckpt100 --split val --conditions "$RUN/conditions/G-ENC.csv" --perturbed-cache "$CACHE/raddino" \
               --batch-size ${GENC_BATCH:-24} --vram-cap-mib 12288 --out-dir "$RUN/generations" --name G-ENC ;;
      G1) gpu $PY $W gen-g1 "${EXT[@]}" --source trained --run-dir experiments/experiment2/runs/G1_seed20261015_20261017T091343Z \
               --checkpoint ckpt50 --split val --conditions "$RUN/conditions/G1.csv" --perturbed-cache "$CACHE/eva" \
               --vram-cap-mib 12288 --out-dir "$RUN/generations" --name G1 ;;
      Lstar) gpu $PY $W gen-g1 "${EXT[@]}" --source trained --run-dir experiments/experiment2b/runs/step2/G3-C2lab_seed20261015 \
               --checkpoint ckpt50 --split val --conditions "$RUN/conditions/Lstar.csv" --vram-cap-mib 12288 \
               --out-dir "$RUN/generations" --name Lstar ;;
    esac
  fi
done
if [ "${LLAVA:-0}" = 1 ] && ! have "$RUN/generations/LLaVA-Rad.csv"; then
  gpu $PY $W llava "${EXT[@]}" --realised "$REAL" --out "$RUN/generations/LLaVA-Rad.csv"
fi
if [ "${CHEXBERT:-1}" = 1 ]; then
  for f in "$RUN"/generations/*.csv; do
    n=$(basename "$f")
    have "$RUN/chexbert/$n" || gpu conda run --no-capture-output -n xraygpt python scripts/evaluate_predictions.py chexbert-label \
        --predictions "$f" --out "$RUN/chexbert/$n" --cache "$RUN/chexbert/chexbert_cache.npz" --device cuda
  done
fi
echo "[exp7] pipeline done: $RUN"
