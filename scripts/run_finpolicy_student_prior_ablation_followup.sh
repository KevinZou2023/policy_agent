#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/outputs/llm_admission/student_prior_ablation"
PARENT_PID_FILE="$OUT/queue.pid"
VARIANT="${FOLLOWUP_VARIANT:-no_price_context}"
STATUS="$OUT/followup_${VARIANT}.status"
LOG="$OUT/followup_${VARIANT}.log"

mkdir -p "$OUT"
exec >>"$LOG" 2>&1

if [[ ! -f "$PARENT_PID_FILE" ]]; then
  echo "missing parent pid file: $PARENT_PID_FILE" >&2
  exit 1
fi
parent_pid="$(tr -d '[:space:]' <"$PARENT_PID_FILE")"
printf 'waiting %s pid=%s parent_pid=%s variant=%s\n' \
  "$(date -Is)" "$$" "$parent_pid" "$VARIANT" >"$STATUS"

while kill -0 "$parent_pid" 2>/dev/null; do
  sleep 30
done

printf 'starting %s pid=%s variant=%s\n' "$(date -Is)" "$$" "$VARIANT" >"$STATUS"
export VARIANTS_CSV="$VARIANT"
exec bash "$ROOT/scripts/run_finpolicy_student_prior_ablation_queue.sh"
