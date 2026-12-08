#!/usr/bin/env bash
# Amendment A-2b-SEEDS step 7: Exp 7 external evaluation of G-ENC seed s and G1 seed s on IU X-ray and VinDr-CXR.
# Seed 20261015 results stay the frozen Exp 7 results; this adds seeds 20261016/17 as a sensitivity analysis.
# Same Exp 7 workers, caches, realised files and decoding as scripts/exp7_pipeline.sh (MODE=external); only the
# checkpoints and their seed-s label sources change:
#   G-ENC_s: experiments/experiment2b/runs/step2/G-ENC_seed$s at its A13 checkpoint, labels = C2-lab seed s (existing
#            Exp 7 C2 seed s probabilities binarised with C2 seed s frozen params; scripts/exp7_c2lab_seed.py, D-2b-12)
#   G1_s:    Exp 2 G1 seed s (ckpt50), labels = C4-lab seed s (new inference with c4lab_seed${s}_full)
# Outputs: experiments/experiment7/runs/external/$ds/seeds/seed$s/ (git-ignored). Accesses are logged by the
# external guard to experiments/experiment7/external_access_log_seeds.csv (3 per seed and dataset).
# Usage: scripts/exp7_seeds_external.sh <seed> <genc_checkpoint> [datasets...]   (DRY=1 prints the commands)
set -euo pipefail
cd "$(dirname "$0")/.."
S=$1; GCK=$2; shift 2
DATASETS=${*:-"iu vindr_test"}
case $S in 20261016|20261017) ;; *) echo "seed $S is not an amendment seed"; exit 2 ;; esac
G1RUN=$(ls -d experiments/experiment2/runs/G1_seed${S}_* | head -1)
GENC=experiments/experiment2b/runs/step2/G-ENC_seed$S
[ -f "$GENC/$GCK.pt" ] || { echo "missing $GENC/$GCK.pt"; exit 2; }
export XRB_EXT_ACCESS_LOG=experiments/experiment7/external_access_log_seeds.csv
PY="env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True conda run --no-capture-output -n xrb-llm python"
W=scripts/exp7_worker.py
if [ "${DRY:-0}" = 1 ]; then gpu() { printf '[dry-gpu] '; printf '%q ' "$@"; echo; }; cpu() { printf '[dry] '; printf '%q ' "$@"; echo; }
else gpu() { echo "[exp7s] $(date -u +%H:%M:%S) $*" | cut -c1-200; scripts/gpu_lock.sh "$@"; }; cpu() { "$@"; }; fi
have() { [ -s "$1" ]; }
for ds in $DATASETS; do
  E=experiments/experiment7/runs/external/$ds; BASE=$E/run; RUN=$E/seeds/seed$S; CACHE=data/cache/exp7/ext_$ds
  REAL=$BASE/realised.csv; STUDIES=$BASE/no_orig_studies.csv
  mkdir -p "$RUN"/{classifiers,conditions,generations,chexbert}
  C0=(); [ "$(wc -l < "$STUDIES")" -gt 1 ] && C0=(--with-c0)        # as exp7_pipeline.sh
  acc() { A=(--external "$ds" --external-manifest "$E/manifest.csv" --external-kind access --external-analysis "$3"
             --external-reason "Exp7 A-2b-SEEDS external access $1/3 ($ds, seed $S): $2"); }
  acc 1 "C4-lab seed $S" inference
  have "$RUN/classifiers/C4-lab_seed$S.csv" || gpu $PY $W exp3 "${A[@]}" classify --split val --model C4-lab --seed "$S" \
      --run-dir "experiments/experiment2/runs/c4lab_seed${S}_full" --realised "$REAL" --studies "$STUDIES" \
      --perturbed-cache "$CACHE/eva" --out "$RUN/classifiers/C4-lab_seed$S.csv"
  # Exp 7 stored C2-lab pred_* only for seed 20261015; derive seed S's from its stored C2 probabilities (D-2b-12)
  have "$RUN/classifiers/C2-lab_seed$S.csv" || cpu /home/shravan/anaconda3/bin/python3 scripts/exp7_c2lab_seed.py \
      --base-run "$BASE" --seed "$S" --out "$RUN/classifiers/C2-lab_seed$S.csv"
  have "$RUN/conditions/G-ENC.csv" || cpu $PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C2-lab_seed$S.csv" \
      --model G-ENC --seed "$S" --split val "${C0[@]}" --out "$RUN/conditions/G-ENC.csv"
  have "$RUN/conditions/G1.csv" || cpu $PY $W conditions --realised "$REAL" --labels "$RUN/classifiers/C4-lab_seed$S.csv" \
      --model G1 --seed "$S" --split val "${C0[@]}" --out "$RUN/conditions/G1.csv"
  acc 2 "G-ENC seed $S" generation
  have "$RUN/generations/G-ENC_seed$S.csv" || gpu $PY $W gen-genc "${A[@]}" --run-dir "$GENC" --checkpoint "$GCK" --split val \
      --conditions "$RUN/conditions/G-ENC.csv" --perturbed-cache "$CACHE/raddino" --batch-size "${GENC_BATCH:-24}" \
      --vram-cap-mib 12288 --out-dir "$RUN/generations" --name "G-ENC_seed$S"
  acc 3 "G1 seed $S" generation
  have "$RUN/generations/G1_seed$S.csv" || gpu $PY $W gen-g1 "${A[@]}" --source trained --run-dir "$G1RUN" --checkpoint ckpt50 \
      --split val --conditions "$RUN/conditions/G1.csv" --perturbed-cache "$CACHE/eva" --vram-cap-mib 12288 \
      --out-dir "$RUN/generations" --name "G1_seed$S"
  for n in "G-ENC_seed$S" "G1_seed$S"; do
    [ -f "$RUN/chexbert/chexbert_cache.npz" ] || [ "${DRY:-0}" = 1 ] || cp "$BASE/chexbert/chexbert_cache.npz" "$RUN/chexbert/"
    have "$RUN/chexbert/$n.csv" || gpu conda run --no-capture-output -n xraygpt python scripts/evaluate_predictions.py \
        chexbert-label --predictions "$RUN/generations/$n.csv" --out "$RUN/chexbert/$n.csv" \
        --cache "$RUN/chexbert/chexbert_cache.npz" --device cuda
  done
done
echo "[exp7s] seed $S done: $DATASETS"
