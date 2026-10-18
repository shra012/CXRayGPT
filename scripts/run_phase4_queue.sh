#!/usr/bin/env bash
# Experiment 2 Phase 4: sequential generator training queue (DESIGN.md sections 2, 8, 10; P3, P6, P7).
#
# Runs, one at a time and in this order (primary pairs before any ablation, gate G-G1):
#   G1 seeds 20261016, 20261017; G0b seeds 20261015/16/17; G2, G4, G3 seeds 20261015/16/17.
# Settings are those of G1 seed 20261015 (PHASE4_G1_SEED1.md): micro-batch 8, effective batch 16,
# bf16 compute, 4-bit NF4 LLM with non-quantised weights in fp32, env xrb-llm, HF_HUB_OFFLINE=1.
# Label-injected variants (G1, G4, G3) get the cross-fitted C4-lab labels of the same seed; the
# label manifest SHA-256 is checked against phase3_summary.json (gate G-LAB) before each such run.
#
# Idempotent restart: a run whose run directory (runs/<V>_seed<S>_*) contains ckpt100.pt is skipped.
# A run directory without ckpt100.pt is incomplete; train_generator.py has no resume, so it is moved
# to <dir>.incomplete-<UTC stamp> and the run restarts from scratch.
#
# Stops the queue (STOPPED line in the status file) on the first non-zero exit, on a peak VRAM above
# 14,848 MiB (higher of nvidia-smi and torch-reserved peaks, P6(8)), on a label-manifest mismatch, or
# if the GPU is not idle before a run. Train split only; no test data is read; no report text is printed.
#
# Usage:
#   scripts/run_phase4_queue.sh --dry-run          # print the plan and commands only
#   setsid nohup scripts/run_phase4_queue.sh > experiments/experiment2/logs/phase4_queue.log 2>&1 < /dev/null &
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${XRB_LLM_PYTHON:-/home/shravan/anaconda3/envs/xrb-llm/bin/python}"
E2="$REPO/experiments/experiment2"
RUNS="$E2/runs"
LOGS="$E2/logs"
STATUS="$LOGS/phase4_queue.status"
LOCK="$LOGS/phase4_queue.lock"
VRAM_LIMIT_MIB=14848
IDLE_MAX_MIB=1024          # GPU memory in use before a run must be below this (only this queue uses the GPU)
IDLE_WAIT_S=1800
MONITOR_INTERVAL_S=10
SEEDS=(20261015 20261016 20261017)

QUEUE=(
  "G1 20261016" "G1 20261017"
  "G0b 20261015" "G0b 20261016" "G0b 20261017"
  "G2 20261015" "G2 20261016" "G2 20261017"
  "G4 20261015" "G4 20261016" "G4 20261017"
  "G3 20261015" "G3 20261016" "G3 20261017"
)

DRY_RUN=0
case "${1:-}" in
  --dry-run) DRY_RUN=1 ;;
  "") ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 64 ;;
esac

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
stamp() { date -u +%Y%m%dT%H%M%SZ; }
status() { [ "$DRY_RUN" = 1 ] && { echo "[dry-run status] $* $(utc)"; return; }; echo "$* $(utc)" >> "$STATUS"; }
stop_queue() { status "STOPPED reason=$1"; echo "STOPPED: $1" >&2; exit 1; }

needs_labels() { case "$1" in G1|G4|G3) return 0 ;; *) return 1 ;; esac; }
labels_dir_rel() { echo "experiments/experiment2/runs/c4lab_labels_seed$1"; }

# Expected label_manifest.json SHA-256 per seed, as recorded at gate G-LAB (phase3_summary.json).
expected_manifest_sha() {
  "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["g_lab"][sys.argv[2]]["manifest_sha256"])' \
    "$E2/phase3_summary.json" "$1"
}

verify_labels() {   # $1 = seed; prints nothing on success, exits the queue on failure
  local seed="$1" dir want got
  dir="$REPO/$(labels_dir_rel "$seed")"
  want="$(expected_manifest_sha "$seed")" || stop_queue "cannot read G-LAB hash for seed $seed"
  [ -f "$dir/label_manifest.json" ] || stop_queue "missing $dir/label_manifest.json"
  got="$(sha256sum "$dir/label_manifest.json" | cut -d' ' -f1)"
  [ "$got" = "$want" ] || stop_queue "label manifest sha256 mismatch seed $seed (got ${got:0:16}, want ${want:0:16})"
  # Recompute every listed file hash and check the manifest's seed (verify_label_manifest, as for seed 1).
  ( cd "$REPO" && "$PY" -c '
import sys
from pathlib import Path
from xraybench.cached_classifiers import verify_label_manifest
man = verify_label_manifest(Path(sys.argv[1]))
if int(man["seed"]) != int(sys.argv[2]):
    raise SystemExit("manifest seed %s != %s" % (man["seed"], sys.argv[2]))
' "$dir" "$seed" ) >/dev/null 2>&1 || stop_queue "verify_label_manifest failed for seed $seed"
  status "LABELS_OK seed=$seed manifest_sha256=$got"
}

set_train_args() {   # $1 variant, $2 seed, $3 run id -> global TRAIN_ARGS (P3/P7 settings of G1 seed 20261015)
  TRAIN_ARGS=(scripts/train_generator.py --variant "$1" --seed "$2")
  needs_labels "$1" && TRAIN_ARGS+=(--labels-dir "$(labels_dir_rel "$2")")
  TRAIN_ARGS+=(--micro-batch 8 --effective-batch 16 --precision bf16 --run-id "$3")
}
show_cmd() { echo "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 $PY ${TRAIN_ARGS[*]}"; }

complete_dir() {   # prints the first run dir of (variant, seed) holding ckpt100.pt
  local d
  for d in "$RUNS/$1_seed$2_"*; do
    [ -d "$d" ] || continue
    case "$d" in *.incomplete-*|*_smoke) continue ;; esac
    [ -f "$d/ckpt100.pt" ] && { echo "$d"; return 0; }
  done
  return 1
}

incomplete_dirs() {
  local d
  for d in "$RUNS/$1_seed$2_"*; do
    [ -d "$d" ] || continue
    case "$d" in *.incomplete-*|*_smoke) continue ;; esac
    [ -f "$d/ckpt100.pt" ] || echo "$d"
  done
}

gpu_mem_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }

wait_gpu_idle() {
  local waited=0 m
  while :; do
    m="$(gpu_mem_used)"
    [ -n "$m" ] || stop_queue "nvidia-smi unavailable"
    [ "$m" -lt "$IDLE_MAX_MIB" ] && return 0
    [ "$waited" -ge "$IDLE_WAIT_S" ] && stop_queue "GPU not idle before run (${m} MiB used after ${waited}s)"
    sleep 30; waited=$((waited + 30))
  done
}

peak_smi_mib() {   # max memory.used in a monitor log
  awk -F', ' 'NR > 1 { gsub(/ MiB/, "", $2); if ($2 + 0 > m) m = $2 + 0 } END { print m + 0 }' "$1"
}

peak_torch_mib() {  # torch reserved peak from run_record.json (0 if absent)
  "$PY" -I -c 'import json,sys
try:
    p = json.load(open(sys.argv[1])).get("peak_vram") or {}
    print(int(round(max(p.get("reserved_mib", 0), p.get("allocated_mib", 0)))))
except Exception:
    print(0)' "$1"
}

CHILD=""; MON=""
cleanup() {
  [ -n "$MON" ] && kill "$MON" 2>/dev/null
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    kill -TERM "$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null
  fi
}
on_signal() { cleanup; CHILD=""; MON=""; status "STOPPED reason=signal_$1"; exit 130; }

# ------------------------------------------------------------------------------------------ main
cd "$REPO" || exit 1
mkdir -p "$LOGS"
if [ "$DRY_RUN" = 0 ]; then
  exec 9>"$LOCK"
  flock -n 9 || { echo "another phase4 queue holds $LOCK" >&2; exit 75; }
  trap cleanup EXIT; trap 'on_signal TERM' TERM; trap 'on_signal INT' INT; trap 'on_signal HUP' HUP
  [ -x "$PY" ] || { status "STOPPED reason=python_not_found"; exit 1; }
  status "QUEUE_START pid=$$ commit=$(git rev-parse --short HEAD) runs=${#QUEUE[@]}"
fi

if [ "$DRY_RUN" = 1 ]; then
  printf '%-3s %-4s %-9s %-8s %s\n' "#" "var" "seed" "action" "command"
  for s in "${SEEDS[@]}"; do
    want="$(expected_manifest_sha "$s")"
    got="$(sha256sum "$REPO/$(labels_dir_rel "$s")/label_manifest.json" | cut -d' ' -f1)"
    echo "labels seed $s: manifest $got $([ "$got" = "$want" ] && echo 'matches G-LAB' || echo 'MISMATCH')"
  done
fi

i=0
for item in "${QUEUE[@]}"; do
  i=$((i + 1))
  read -r V S <<< "$item"
  vl="$(echo "$V" | tr '[:upper:]' '[:lower:]')"
  tag="phase4_${vl}_seed${S}"
  run_log="$LOGS/${tag}.log"
  mon_log="$LOGS/gpu_monitor_${tag}.log"

  if done_dir="$(complete_dir "$V" "$S")"; then
    [ "$DRY_RUN" = 1 ] && { printf '%-3s %-4s %-9s %-8s %s\n' "$i" "$V" "$S" "skip" "(complete: ${done_dir#$REPO/})"; continue; }
    grep -q '"finished_utc"' "$done_dir/run_record.json" 2>/dev/null \
      || status "WARN $V $S ckpt100_without_finished_utc dir=${done_dir#$REPO/}"
    status "SKIP $V $S complete dir=${done_dir#$REPO/}"
    continue
  fi

  run_id="${V}_seed${S}_$(stamp)"
  set_train_args "$V" "$S" "$run_id"
  cmd="$(show_cmd)"
  if [ "$DRY_RUN" = 1 ]; then
    moves="$(incomplete_dirs "$V" "$S" | sed "s|$REPO/||" | tr '\n' ' ')"
    printf '%-3s %-4s %-9s %-8s %s\n' "$i" "$V" "$S" "train" "$cmd"
    [ -n "$moves" ] && echo "    (would move aside incomplete: $moves)"
    continue
  fi

  # Incomplete earlier attempts: move aside (no resume support), together with their logs.
  ts="$(stamp)"
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    mv "$d" "$d.incomplete-$ts" || stop_queue "cannot move incomplete dir $d"
    status "MOVED $V $S ${d#$REPO/} -> ${d#$REPO/}.incomplete-$ts"
  done < <(incomplete_dirs "$V" "$S")
  for f in "$run_log" "$mon_log"; do [ -e "$f" ] && mv "$f" "$f.prev-$ts"; done

  needs_labels "$V" && verify_labels "$S"
  wait_gpu_idle

  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem,power.draw,clocks_event_reasons.active,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_power_brake_slowdown \
    --format=csv -l "$MONITOR_INTERVAL_S" > "$mon_log" 2>&1 &
  MON=$!

  status "START $V $S run_id=$run_id log=${run_log#$REPO/}"
  t0=$(date +%s)
  echo "# $cmd" > "$run_log"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 "$PY" "${TRAIN_ARGS[@]}" >> "$run_log" 2>&1 < /dev/null &
  CHILD=$!
  wait "$CHILD"; rc=$?
  CHILD=""
  sleep "$MONITOR_INTERVAL_S"; kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null; MON=""
  wall=$(( $(date +%s) - t0 ))
  status "EXIT $V $S code=$rc wall_s=$wall"
  [ "$rc" -eq 0 ] || stop_queue "$V seed $S exited with code $rc (see ${run_log#$REPO/})"

  smi="$(peak_smi_mib "$mon_log")"
  torch_peak="$(peak_torch_mib "$RUNS/$run_id/run_record.json")"
  peak=$(( smi > torch_peak ? smi : torch_peak ))
  [ -f "$RUNS/$run_id/ckpt100.pt" ] || stop_queue "$V seed $S exited 0 but $run_id has no ckpt100.pt"
  status "FINISH $V $S run_id=$run_id peak_smi_mib=$smi peak_torch_mib=$torch_peak wall_s=$wall"
  [ "$peak" -le "$VRAM_LIMIT_MIB" ] || stop_queue "$V seed $S peak VRAM ${peak} MiB > ${VRAM_LIMIT_MIB} MiB"
done

[ "$DRY_RUN" = 1 ] || status "QUEUE_DONE"
