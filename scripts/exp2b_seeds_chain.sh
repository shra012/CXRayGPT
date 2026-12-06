#!/usr/bin/env bash
# Amendment A-2b-SEEDS steps 6-8, unattended after training: waits for the seed training queue
# (scripts/exp2b_seeds_queue.sh) to exit, checks that both seeds have their A13 selections, writes the per-seed test
# freezes and commits them (explicit paths) before any test access, then runs, one GPU job at a time:
#   MIMIC test per seed (exp2b_seeds_test.py run), Exp 7 external per seed (exp7_seeds_external.sh),
#   Exp 3 arm E per seed (run_experiment3_arm_e.py with XRB_ARME_SEED), then the 3-seed analyses.
# No automatic retry: the first failure stops the chain (log: logs/exp2b_seeds_chain.log).
# Usage: nohup bash scripts/exp2b_seeds_chain.sh <queue_pid> >> logs/exp2b_seeds_chain.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
QPID=${1:-}
SEEDS="20261016 20261017"
BASE=/home/shravan/anaconda3/bin/python3
LLM=/home/shravan/anaconda3/envs/xrb-llm/bin/python
SEL=experiments/experiment2b/runs/step2/scoring/selection
say() { echo "== $(date -u +%FT%TZ) $*"; }
die() { say "STOPPED: $*"; exit 1; }

if [ -n "$QPID" ]; then
  say "waiting for training queue pid $QPID"
  while kill -0 "$QPID" 2>/dev/null; do sleep 60; done
fi
for s in $SEEDS; do
  for m in G-ENC G3-C2lab; do
    f=$SEL/selection_${m}_seed$s.json
    $BASE -c "import json,sys; d=json.load(open('$f')); sys.exit(0 if d.get('finished_utc') else 1)" 2>/dev/null \
      || die "missing or unfinished $f (training queue incomplete)"
  done
done

say "step 6 freezes"
FZ=()
for s in $SEEDS; do
  f=experiments/experiment2b/seeds/TEST_FREEZE_SEED$s.json
  [ -f "$f" ] || $BASE scripts/exp2b_seeds_test.py freeze --seed "$s" || die "freeze seed $s"
  FZ+=("$f")
done
if ! git ls-files --error-unmatch "${FZ[@]}" >/dev/null 2>&1; then
  git add -- "${FZ[@]}" && git commit -m "Exp 2b seeds: per-seed test freezes for seeds 20261016/17 (A-2b-SEEDS step 6)" -- "${FZ[@]}" \
    || die "commit of the freezes"
  git push origin main || say "push failed (freezes committed locally)"
fi

for s in $SEEDS; do
  say "step 6 MIMIC test seed $s"
  $BASE scripts/exp2b_seeds_test.py run --seed "$s" || die "MIMIC test seed $s"
done
for s in $SEEDS; do
  ck=$($BASE -c "import json; print(json.load(open('experiments/experiment2b/seeds/TEST_FREEZE_SEED$s.json'))['systems']['G-ENC']['checkpoint'])")
  say "step 7 Exp 7 external seed $s (G-ENC $ck)"
  bash scripts/exp7_seeds_external.sh "$s" "$ck" iu vindr_test || die "Exp 7 external seed $s"
done
for s in $SEEDS; do
  say "step 8 Exp 3 arm E seed $s"
  XRB_ARME_SEED=$s $BASE scripts/run_experiment3_arm_e.py run --phase test --test-run \
    --reason "Exp3 arm E seed $s planned access (queue run): A-2b-SEEDS step 8" || die "Exp 3 arm E seed $s"
done

say "analyses"
$BASE scripts/exp2b_seeds_test.py analyze || die "MIMIC 3-seed analysis"
$LLM scripts/exp7_seeds_eval.py || die "Exp 7 3-seed analysis"
say "CHAIN_DONE"
