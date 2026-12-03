#!/usr/bin/env bash
# Experiment 5 single-use test run (ANALYSIS_FREEZE.json; DESIGN.md section 10) or its preflight.
# Usage: scripts/exp5_test.sh test|preflight
#   test      : 7 guarded accesses in order: RADNLI (J + J2), T1, T2 (generation CLEAN), T3 (CONTRA + NORMAL in
#               one manifest), T4 (CheXbert + RadGraph), T5 (judges), T6 (single evaluation).
#   preflight : the same chain on the first 16 val-hold studies (split val, RadNLI dev first 16 pairs; no guard row).
# Every GPU step runs through scripts/gpu_lock.sh (experiments/experiment5/runs/gpu_job.sh, Exp 5 GPU ledger).
# Stops at the first failure; a failed step after its access row is NOT retried by this script (a retry needs a
# logged deviation). Outputs are git-ignored; nothing prints report text.
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=$1
case "$MODE" in test|preflight) ;; *) echo "mode must be test or preflight"; exit 2;; esac
R=experiments/experiment5/runs; D=$R/$MODE; L=experiments/experiment5/logs/$MODE; J=$R/gpu_job.sh
mkdir -p "$D" "$L" "$D/generations" "$D/chexbert" "$D/radgraph" "$D/judge" "$D/eval" "$D/scorer_cache"
PY=/home/shravan/anaconda3/bin/python
LLM="conda run --no-capture-output -n xrb-llm python"
CHX="conda run --no-capture-output -n xraygpt python"
RG=/home/shravan/venvs/xrb-radgraph/bin/python
GEM=/home/shravan/venvs/xrb-gemma/bin/python
T="$PY scripts/exp5_test.py --mode $MODE"
AFT=$R/aft/A-FT_seed20261015
CKSHA=ba6c3932766825e9cf955514017d677a23d031e1ff516516411414a3c698f812
if [ "$MODE" = test ]; then SET=test; SPLIT=test; TESTARGS=(--test-run); else SET=preflight; SPLIT=val; TESTARGS=(); fi
TAG=${SET}__A-FT__k3__rag_injected; SRC=${SET}__A-EX__k3__rag_injected
step() { echo "[$(date -u +%FT%TZ)] $*"; }
die() { step "FAILED: $*"; exit 1; }

# RADNLI: one access, both judges
if [ ! -s "$D/radnli_summary.json" ]; then
  [ -s "$D/access_RADNLI.json" ] || $T access --step RADNLI --reason "RadNLI test judge validation of J (Gemma-4-E4B-it P2) and J2 (DeBERTa-v3-base), D9" || die access_RADNLI
  [ -s "$D/radnli_J.json" ] || $J "radnliJ_$MODE" "$L/radnli_J.log" $GEM scripts/exp5_judge.py radnli-test --family gemma --access-file "$D/access_RADNLI.json" --out-dir "$D" || die radnli_J
  [ -s "$D/radnli_J2.json" ] || $J "radnliJ2_$MODE" "$L/radnli_J2.log" $LLM scripts/exp5_judge.py radnli-test --family xenc --access-file "$D/access_RADNLI.json" --out-dir "$D" || die radnli_J2
  $T radnli-summary || die radnli_summary
fi
step RADNLI done

# T1: retrieval, manifests, R-COPY (CPU)
[ -s "$D/t1_summary.json" ] || $T t1 --reason "T1 retrieval (A-EX RAD-DINO kNN, k 3), condition manifests, R-COPY" || die T1
step T1 done
msha() { $PY -c "import json,sys;print(json.load(open('$D/t1_summary.json'))['manifests_sha256'][sys.argv[1]])" "$1"; }

gen() {  # gen <manifest key> <run name> <reason>
  local name=$2
  [ -s "$D/generations/$name.csv" ] && return 0
  local ra=(); [ "$MODE" = test ] && ra=(--reason "Exp 5 $3 single-use run (user-approved 2026-12-01)")
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $J "gen_$name" "$L/gen_$name.log" $LLM scripts/exp5_generate.py \
    --run-dir $AFT --checkpoint ckpt100 --expect-checkpoint-sha256 $CKSHA --split $SPLIT "${TESTARGS[@]}" "${ra[@]}" \
    --conditions "$D/conditions/${SRC}__$1.csv" --conditions-sha256 "$(msha "$1")" --batch-size 12 --vram-cap-mib 12288 \
    --out-dir "$D/generations" --name "$name"
}
# T2 / T3: generation (the engine logs one guarded access each)
gen CLEAN "${TAG}__CLEAN" "T2 R* generation CLEAN" || die T2
step T2 done
gen T3 "${TAG}__T3" "T3 R* distractor generations CONTRA+NORMAL" || die T3
step T3 done

# T4: CheXbert + RadGraph of R-COPY, CLEAN, CONTRA, NORMAL
if [ ! -s "$D/radgraph/${SET}__R-COPY.csv" ]; then
  [ -s "$D/access_T4.json" ] || $T access --step T4 --reason "T4 CheXbert + RadGraph of R-COPY, CLEAN, CONTRA, NORMAL" || die access_T4
  [ -s "$D/generations/${TAG}__NORMAL.csv" ] || $T split-t3 || die split_t3
  for n in ${TAG}__CLEAN ${TAG}__CONTRA ${TAG}__NORMAL ${SET}__R-COPY; do
    [ -s "$D/chexbert/$n.csv" ] || $J "chexbert_$n" "$L/chexbert_$n.log" $CHX scripts/evaluate_predictions.py chexbert-label \
      --predictions "$D/generations/$n.csv" --out "$D/chexbert/$n.csv" --cache "$D/chexbert/chexbert_cache.npz" --device cuda || die "chexbert $n"
  done
  for n in ${TAG}__CLEAN ${TAG}__CONTRA ${TAG}__NORMAL ${SET}__R-COPY; do
    [ -s "$D/radgraph/$n.csv" ] || $J "radgraph_$n" "$L/radgraph_$n.log" $RG scripts/evaluate_predictions.py radgraph-score \
      --predictions "$D/generations/$n.csv" --split $SPLIT --reference-column report_target --out "$D/radgraph/$n.csv" \
      --cache "$D/scorer_cache/radgraph_annotations.json.gz" --device cuda || die "radgraph $n"
  done
fi
step T4 done

# T5: judges (J on CLEAN / CONTRA / NORMAL pairs, J2 on CLEAN, sentence CheXbert labels of CLEAN)
if [ ! -s "$D/chexbert/sent_${TAG}__CLEAN.csv" ]; then
  [ -s "$D/access_T5.json" ] || $T access --step T5 --reason "T5 judge J on CLEAN/CONTRA/NORMAL, J2 on CLEAN, sentence CheXbert" || die access_T5
  [ -s "$D/judge/sent_${TAG}__NORMAL.csv" ] || $T pairs || die pairs
  for c in CLEAN CONTRA NORMAL; do n=${TAG}__$c
    [ -s "$D/judge/J_$n.npz" ] || $J "judgeJ_$n" "$L/judgeJ_$n.log" $GEM scripts/exp5_judge.py pairs --family gemma --prompt P2 \
      --pairs "$D/judge/pairs_$n.jsonl" --out "$D/judge/J_$n.npz" || die "judge J $n"
  done
  n=${TAG}__CLEAN
  [ -s "$D/judge/J2_$n.npz" ] || $J "judgeJ2_$n" "$L/judgeJ2_$n.log" $LLM scripts/exp5_judge.py pairs --family xenc --model deberta-v3-base \
    --pairs "$D/judge/pairs_$n.jsonl" --out "$D/judge/J2_$n.npz" || die "judge J2"
  $J "chexbert_sent_$n" "$L/chexbert_sent_$n.log" $CHX scripts/evaluate_predictions.py chexbert-label \
    --predictions "$D/judge/sentgen_$n.csv" --out "$D/chexbert/sent_$n.csv" --cache "$D/chexbert/chexbert_cache.npz" --device cuda || die "sentence chexbert"
fi
step T5 done

# T6: single evaluation (CPU)
[ -s "$D/eval/test_results.json" ] || $T t6 --reason "T6 single evaluation: all metrics, family F, gates" || die T6
step T6 done
echo EXP5_${MODE^^}_DONE
