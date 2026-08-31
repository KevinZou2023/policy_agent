#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="$root/outputs/llm_admission/distill_2025_other_bases_full_state"
status_file="$output_dir/status.txt"
mkdir -p "$output_dir"
exec >> "$output_dir/background.log" 2>&1

source "$HOME/miniconda3/etc/profile.d/conda.sh"
cd "$root"
printf 'inference_running\n' > "$status_file"
conda activate policy-llm-311
python scripts/infer_llm_admission.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --adapter_path runs/llm_admission_lora/policy_gate_full_state_2023_2024_mr_r16_alllinear_e2 \
  --input outputs/llm_admission/distill_2025_bnh_full_state/test.jsonl \
  --additional-input outputs/llm_admission/distill_2025_trend_full_state/test.jsonl \
  --additional-input outputs/llm_admission/distill_2025_defensive_full_state/test.jsonl \
  --additional-input outputs/llm_admission/distill_2025_cash_full_state/test.jsonl \
  --output outputs/llm_admission/distill_2025_other_bases_full_state/predictions_rollout.csv \
  --jsonl-output outputs/llm_admission/distill_2025_other_bases_full_state/predictions_rollout.jsonl \
  --max_new_tokens 192 \
  --batch-size 20 \
  --use-model-target-exposure \
  --rollout-state

printf 'finalizing\n' > "$status_file"
conda activate policy-agent-312
python scripts/finalize_llm_admission_other_bases.py \
  --predictions outputs/llm_admission/distill_2025_other_bases_full_state/predictions_rollout.csv \
  --truth 'B&H=outputs/llm_admission/distill_2025_bnh_full_state/test.jsonl' \
  --truth 'TREND=outputs/llm_admission/distill_2025_trend_full_state/test.jsonl' \
  --truth 'DEFENSIVE=outputs/llm_admission/distill_2025_defensive_full_state/test.jsonl' \
  --truth 'CASH=outputs/llm_admission/distill_2025_cash_full_state/test.jsonl' \
  --output-dir outputs/llm_admission/distill_2025_other_bases_full_state
printf 'complete\n' > "$status_file"
