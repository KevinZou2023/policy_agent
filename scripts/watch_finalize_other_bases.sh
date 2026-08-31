#!/usr/bin/env bash
set -u

inference_pid="${1:?usage: watch_finalize_other_bases.sh INFERENCE_PID}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="$root/outputs/llm_admission/distill_2025_other_bases_full_state"
prediction_file="$output_dir/predictions_rollout.csv"
status_file="$output_dir/status.txt"

mkdir -p "$output_dir"
exec >> "$output_dir/watcher.log" 2>&1
printf 'inference_running pid=%s\n' "$inference_pid" > "$status_file"
while kill -0 "$inference_pid" 2>/dev/null; do
  sleep 60
done

if [[ ! -s "$prediction_file" ]]; then
  printf 'failed: inference ended without %s\n' "$prediction_file" > "$status_file"
  exit 1
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate policy-agent-312
cd "$root"
printf 'finalizing\n' > "$status_file"
python scripts/finalize_llm_admission_other_bases.py \
  --predictions "$prediction_file" \
  --truth 'B&H=outputs/llm_admission/distill_2025_bnh_full_state/test.jsonl' \
  --truth 'TREND=outputs/llm_admission/distill_2025_trend_full_state/test.jsonl' \
  --truth 'DEFENSIVE=outputs/llm_admission/distill_2025_defensive_full_state/test.jsonl' \
  --truth 'CASH=outputs/llm_admission/distill_2025_cash_full_state/test.jsonl' \
  --output-dir outputs/llm_admission/distill_2025_other_bases_full_state
printf 'complete\n' > "$status_file"
