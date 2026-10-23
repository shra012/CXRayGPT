#!/usr/bin/env bash
# One-off for user decision B2 (experiments/experiment2/BUDGET_LOG.md, 2026-10-23): GREEN on a patient-level
# test subset. Runs detached next to the Phase 7 queue that was launched before B2 (commit 55495f0):
#   1. waits until that queue STARTs its first GREEN job (scoring, not a test access) and stops the queue there
#      (SIGTERM; the GREEN child is terminated, no output exists yet). Every test access (1-51) and the CheXbert /
#      RadGraph scoring finished before this point; the access log is untouched.
#   2. marks the stop as intentional and user-approved (status NOTE line + phase7_failure.json fields).
#   3. re-runs the VAL preflight (required: the executor resumes only with a preflight of the same code; the
#      earlier preflight outputs are moved aside so every check really re-runs; no test access).
#   4. resumes: run_phase7_test.sh --resume-approved B2 (no --rerun-access: no logged access can repeat; the
#      executor's precheck runs again and refuses on any problem).
# Log: experiments/experiment2/logs/phase7_b2_switch.log (aggregates only).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="${XRB_BASE_PYTHON:-/home/shravan/anaconda3/bin/python3}"
S=experiments/experiment2/logs/phase7_test_queue.status
QLOG=experiments/experiment2/logs/phase7_test_queue.log
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
PID=$(grep QUEUE_START "$S" | tail -1 | sed -E 's/.*pid=([0-9]+).*/\1/')
say "watching Phase 7 queue pid=$PID for the first GREEN job"
while :; do
  if grep -qE "^START p7_green_G" "$S"; then break; fi
  if grep -qE "^(STOPPED|QUEUE_DONE|REFUSED)" "$S"; then say "queue ended before the GREEN boundary; nothing done"; exit 1; fi
  if ! kill -0 "$PID" 2>/dev/null; then say "queue process gone before the GREEN boundary; nothing done"; exit 1; fi
  sleep 1
done
say "first GREEN job started: $(grep -E '^START p7_green_G' "$S" | head -1 | cut -d' ' -f2); stopping the queue (B2)"
kill -TERM "$PID"
for _ in $(seq 1 240); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$PID" 2>/dev/null; then say "queue did not exit; aborting the switch"; exit 2; fi
"$PY" - <<'PYEOF'
import json, datetime, pathlib
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
f = pathlib.Path("experiments/experiment2/runs/scoring/test/phase7_failure.json")
rec = json.loads(f.read_text()) if f.exists() else {}
rec.update({"intentional": True, "user_approved": True, "decision": "B2 (BUDGET_LOG.md, 2026-10-23)",
            "kind": "intentional stop at the boundary before the first GREEN job (scoring, not an access); not a failure",
            "annotated_utc": now})
f.parent.mkdir(parents=True, exist_ok=True)
f.write_text(json.dumps(rec, indent=1))
with open("experiments/experiment2/logs/phase7_test_queue.status", "a") as fh:
    fh.write(f"NOTE the STOPPED line above is an intentional user-approved stop before the first GREEN job "
             f"(decision B2); not a failure {now}\n")
PYEOF
say "stop recorded as intentional (B2)"
PF=experiments/experiment2/runs/scoring/preflight
if [ -d "$PF" ]; then mv "$PF" "${PF}_before_B2_$(date -u +%Y%m%dT%H%M%SZ)"; fi
say "re-running the val preflight with the B2 code"
scripts/run_phase7_preflight.sh >> experiments/experiment2/logs/phase7_preflight_queue.log 2>&1
OK=$("$PY" -c "import json;print(json.load(open('$PF/PREFLIGHT.json')).get('passed'))" 2>/dev/null)
if [ "$OK" != "True" ]; then say "preflight did not pass; NOT resuming (see $PF/PREFLIGHT.json)"; exit 3; fi
say "preflight passed; resuming with --resume-approved B2"
scripts/run_phase7_test.sh --resume-approved B2 >> "$QLOG" 2>&1
say "resumed queue exited with code $?"
