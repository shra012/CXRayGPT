#!/usr/bin/env bash
# Experiment 7 image pipeline (val only here): caches -> classifiers -> end-to-end labels -> condition
# manifests -> G-ENC / G1 / L* generation -> CheXbert labels. Every GPU step goes through
# scripts/gpu_lock.sh (one GPU job machine-wide). Outputs are git-ignored; no text is printed.
#
# Usage: scripts/exp7_pipeline.sh <run_dir> <realised.csv> <studies.csv> <cache_tag> [external args...]
#   external args (format checks / external accesses) are passed to every exp7_worker step, e.g.
#   --external iu --external-manifest <m> --external-kind format_check --external-reason "<why>"
# Env: SYSTEMS (default "G-ENC G1 Lstar"), CLS_SEEDS (default "20261015 20261016 20261017"), LLAVA=1 to add LLaVA-Rad.
# Single-use runs (after ANALYSIS_FREEZE.json), each step logged with its frozen plan number:
#   MODE=test      MIMIC audit_test robustness (T9-T16): --split test --test-run --reason "Exp7 planned access T<n>/17: ..."
#                  LLAVA_REAL=<rext.realised.csv> gives the reduced LLaVA-Rad set (T16); NO_C0=1 (C0 = Phase 7 files)
#   MODE=external  EXT_DS=<iu|chexpert_valid|vindr_test> EXT_MANIFEST=<frozen manifest>: external access n/10 per step
# Invocation granularity is finer than the plan (e.g. 3 classifier seeds = 3 logged rows under one plan
# number, D-E7-7); G-ACCESS-7 counts distinct plan numbers.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1; REAL=$2; STUDIES=$3; TAG=$4; shift 4
EXT=("$@")
SYSTEMS=${SYSTEMS:-"G-ENC G1 Lstar"}
CLS_SEEDS=${CLS_SEEDS:-"20261015 20261016 20261017"}
CACHE=data/cache/exp7/$TAG
MODE=${MODE:-val}
SPLIT=val; [ "$MODE" = test ] && SPLIT=test
# acc <plan n> <what>: the access arguments for one step (empty in val mode; EXT for format checks)
acc() {
  case $MODE in
    test) A=(--test-run --reason "Exp7 planned access T$1/17: $2 (robustness, audit_test)") ;;
    external) A=(--external "$EXT_DS" --external-manifest "$EXT_MANIFEST" --external-kind access
                 --external-analysis "${3:-}" --external-reason "Exp7 planned external access $1/10 ($EXT_DS): $2") ;;
    *) A=("${EXT[@]}") ;;
  esac
}
mkdir -p "$RUN"/{classifiers,conditions,generations,chexbert} "$CACHE"
# Exp 3 sets this allocator option for every xrb-llm GPU job (not for the xraygpt env, P12)
PY="env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True conda run --no-capture-output -n xrb-llm python"
W=scripts/exp7_worker.py
if [ "${DRY:-0}" = 1 ]; then PY="echo [dry] python"; gpu() { printf '[dry-gpu] '; printf '%q ' "$@"; echo; }; else
gpu() { echo "[exp7] $(date -u +%H:%M:%S) $*" | cut -c1-220; scripts/gpu_lock.sh "$@"; }; fi
have() { [ -s "$1" ]; }

acc 9 "RAD-DINO + EVA caches"; [ $MODE = external ] && acc 1 "RAD-DINO + EVA/Q-Former caches" feature_cache
have "$CACHE/eva/meta.json" && grep -q '"complete": true' "$CACHE/eva/meta.json" || \
  gpu $PY $W exp3 "${A[@]}" cache-perturbed --split $SPLIT --perturbations "$REAL" --out "$CACHE/eva" --batch-size 32
have "$CACHE/raddino.json" || \
  gpu $PY $W armE "${A[@]}" cache-raddino --split $SPLIT --realised "$REAL" --out "$CACHE/raddino" --record "$CACHE/raddino.json"
for s in $CLS_SEEDS; do
  acc 10 "C2 seed $s"; [ $MODE = external ] && acc 3 "C2 (+C2-lab) seed $s" inference
  have "$RUN/classifiers/C2_seed$s.csv" || gpu $PY $W armE "${A[@]}" classify --split $SPLIT --model C2 --seed $s \
      --realised "$REAL" --studies "$STUDIES" --out "$RUN/classifiers/C2_seed$s.csv"
  acc 12 "K-RAD seed $s"; [ $MODE = external ] && acc 4 "K-RAD (+K-ENS3) seed $s" inference
  have "$RUN/classifiers/K-RAD_seed$s.csv" || gpu $PY $W armE "${A[@]}" classify --split $SPLIT --model K-RAD --seed $s \
      --realised "$REAL" --studies "$STUDIES" --perturbed-cache "$CACHE/raddino" --out "$RUN/classifiers/K-RAD_seed$s.csv"
  acc 11 "C1 seed $s"; [ $MODE = external ] && acc 2 "C1 seed $s" inference
  have "$RUN/classifiers/C1_seed$s.csv" || gpu $PY $W exp3 "${A[@]}" classify --split $SPLIT --model C1 --seed $s \
      --run-dir experiments/experiment2/runs/c1_densenet121_224_seed$s --realised "$REAL" --studies "$STUDIES" \
      --out "$RUN/classifiers/C1_seed$s.csv"
done
acc 13 "C4-lab"; [ $MODE = external ] && acc 5 "C4-lab" inference
have "$RUN/classifiers/C4-lab_seed20261015.csv" || gpu $PY $W exp3 "${A[@]}" classify --split $SPLIT --model C4-lab \
    --seed 20261015 --run-dir experiments/experiment2/runs/c4lab_seed20261015_full --realised "$REAL" \
    --studies "$STUDIES" --perturbed-cache "$CACHE/eva" --out "$RUN/classifiers/C4-lab_seed20261015.csv"
if [ "$(echo $CLS_SEEDS | wc -w)" = 3 ] && ! have "$RUN/classifiers/K-ENS3_seeds3.csv"; then
  m() { echo "$1=$(for s in $CLS_SEEDS; do printf '%s,' "$RUN/classifiers/$1_seed$s.csv"; done | sed 's/,$//')"; }
  # the ensemble reads only this run's own classifier outputs (no images, no labels): logged under the
  # K-RAD plan step in test mode because the engine guards every --split test invocation
  T=(); [ $MODE = test ] && { acc 12 "K-ENS3 ensemble of C2, C1, K-RAD"; T=("${A[@]}"); }
  $PY $W armE ensemble --split $SPLIT "${T[@]}" --member "$(m C2)" --member "$(m C1)" --member "$(m K-RAD)" \
      --out "$RUN/classifiers/K-ENS3_seeds3.csv"
fi
C0=(); [ "$(wc -l < "$STUDIES")" -gt 1 ] && [ "${NO_C0:-0}" != 1 ] && C0=(--with-c0)
$PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C2_seed20261015.csv" --model G-ENC --split $SPLIT "${C0[@]}" --out "$RUN/conditions/G-ENC.csv"
$PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C4-lab_seed20261015.csv" --model G1 --split $SPLIT "${C0[@]}" --out "$RUN/conditions/G1.csv"
$PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C2_seed20261015.csv" --model G3 --split $SPLIT "${C0[@]}" --out "$RUN/conditions/Lstar.csv"
for sys in $SYSTEMS; do
  out=$RUN/generations/$sys.csv
  if ! have "$out"; then
    case $sys in
      G-ENC) acc 14 "G-ENC generation, 18 conditions"; [ $MODE = external ] && acc 6 "G-ENC" generation
             gpu $PY $W gen-genc "${A[@]}" --run-dir experiments/experiment2b/runs/step2/G-ENC_seed20261015 \
               --checkpoint ckpt100 --split $SPLIT --conditions "$RUN/conditions/G-ENC.csv" --perturbed-cache "$CACHE/raddino" \
               --batch-size ${GENC_BATCH:-24} --vram-cap-mib 12288 --out-dir "$RUN/generations" --name G-ENC ;;
      G1) acc 15 "G1 generation, 18 conditions"; [ $MODE = external ] && acc 7 "G1" generation
             gpu $PY $W gen-g1 "${A[@]}" --source trained --run-dir experiments/experiment2/runs/G1_seed20261015_20261017T091343Z \
               --checkpoint ckpt50 --split $SPLIT --conditions "$RUN/conditions/G1.csv" --perturbed-cache "$CACHE/eva" \
               --vram-cap-mib 12288 --out-dir "$RUN/generations" --name G1 ;;
      Lstar) [ $MODE = test ] && { echo "L* is not in the test plan"; exit 3; }; acc 0 x; [ $MODE = external ] && acc 9 "L*" generation
             gpu $PY $W gen-g1 "${A[@]}" --source trained --run-dir experiments/experiment2b/runs/step2/G3-C2lab_seed20261015 \
               --checkpoint ckpt50 --split $SPLIT --conditions "$RUN/conditions/Lstar.csv" --vram-cap-mib 12288 \
               --out-dir "$RUN/generations" --name Lstar ;;
    esac
  fi
done
if [ "${LLAVA:-0}" = 1 ] && ! have "$RUN/generations/LLaVA-Rad.csv"; then
  acc 16 "LLaVA-Rad reduced set R1/R2/R4 x L2/L3 (R-ext)"; [ $MODE = external ] && acc 8 "LLaVA-Rad" generation
  LT=(); [ $MODE = test ] && LT=(--split test)
  gpu $PY $W llava "${A[@]}" "${LT[@]}" --realised "${LLAVA_REAL:-$REAL}" --out "$RUN/generations/LLaVA-Rad.csv"
fi
if [ "${CHEXBERT:-1}" = 1 ]; then
  for f in "$RUN"/generations/*.csv; do
    n=$(basename "$f")
    have "$RUN/chexbert/$n" || gpu conda run --no-capture-output -n xraygpt python scripts/evaluate_predictions.py chexbert-label \
        --predictions "$f" --out "$RUN/chexbert/$n" --cache "$RUN/chexbert/chexbert_cache.npz" --device cuda
  done
fi
echo "[exp7] pipeline done: $RUN"
