#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/vincent/kevin/policy_agent
DATA_DIR="$ROOT/outputs/llm_admission/multibase_lambda092"
OUT_DIR="$ROOT/outputs/llm_admission/distill_2025_allbases_lambda092_balanced"
ADAPTER="$ROOT/runs/llm_admission_lora/policy_gate_full_state_2023_2024_allbases_lambda092_balanced_e2"
STATUS="$OUT_DIR/status.txt"
LOG="$OUT_DIR/inference.log"

mkdir -p "$OUT_DIR"
: > "$LOG"
echo preparing > "$STATUS"
trap 'echo failed > "$STATUS"' ERR

for base in bnh mr trend defensive cash; do
  : > "$DATA_DIR/test_2025_${base}.jsonl"
done
while IFS= read -r line; do
  case "$line" in
    *'"base":"B&H"'*) printf '%s\n' "$line" >> "$DATA_DIR/test_2025_bnh.jsonl" ;;
    *'"base":"MR"'*) printf '%s\n' "$line" >> "$DATA_DIR/test_2025_mr.jsonl" ;;
    *'"base":"TREND"'*) printf '%s\n' "$line" >> "$DATA_DIR/test_2025_trend.jsonl" ;;
    *'"base":"DEFENSIVE"'*) printf '%s\n' "$line" >> "$DATA_DIR/test_2025_defensive.jsonl" ;;
    *'"base":"CASH"'*) printf '%s\n' "$line" >> "$DATA_DIR/test_2025_cash.jsonl" ;;
  esac
done < "$DATA_DIR/test_2025_all.jsonl"

source /home/vincent/miniconda3/etc/profile.d/conda.sh
conda activate policy-llm-311
cd "$ROOT"

echo inference_running > "$STATUS"
python scripts/infer_llm_admission.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --adapter_path "$ADAPTER" \
  --input "$DATA_DIR/test_2025_all.jsonl" \
  --output "$OUT_DIR/predictions_rollout.csv" \
  --jsonl-output "$OUT_DIR/predictions_rollout.jsonl" \
  --max_new_tokens 192 \
  --batch-size 25 \
  --use-model-target-exposure \
  --rollout-state \
  >> "$LOG" 2>&1

conda activate policy-agent-312
echo finalizing > "$STATUS"
python scripts/finalize_llm_admission_other_bases.py \
  --predictions "$OUT_DIR/predictions_rollout.csv" \
  --truth "B&H=$DATA_DIR/test_2025_bnh.jsonl" \
  --truth "MR=$DATA_DIR/test_2025_mr.jsonl" \
  --truth "TREND=$DATA_DIR/test_2025_trend.jsonl" \
  --truth "DEFENSIVE=$DATA_DIR/test_2025_defensive.jsonl" \
  --truth "CASH=$DATA_DIR/test_2025_cash.jsonl" \
  --output-dir "$OUT_DIR" \
  --start-date 2025-01-01 \
  --end-date 2025-12-31 \
  >> "$LOG" 2>&1

echo complete > "$STATUS"
