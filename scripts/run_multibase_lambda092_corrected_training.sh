#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/vincent/kevin/policy_agent
RUN_NAME=policy_gate_full_state_2023_2024_allbases_lambda092_corrected_v2_e2
OUTPUT_DIR="$ROOT/runs/llm_admission_lora/$RUN_NAME"
STATUS_DIR="$ROOT/outputs/llm_admission/multibase_lambda092_corrected"
LOG_FILE="$STATUS_DIR/training.log"
STATUS_FILE="$STATUS_DIR/training_status.txt"

mkdir -p "$OUTPUT_DIR" "$STATUS_DIR"
: > "$LOG_FILE"
echo training_running > "$STATUS_FILE"
trap 'echo training_failed > "$STATUS_FILE"' ERR

source /home/vincent/miniconda3/etc/profile.d/conda.sh
conda activate policy-llm-311
cd "$ROOT"

python scripts/train_llm_admission_lora.py \
  --model_name_or_path /mnt/d/models/Qwen2.5-7B-Instruct \
  --train_file outputs/llm_admission/multibase_lambda092_corrected/train_2023_2024.jsonl \
  --valid_file outputs/llm_admission/multibase_lambda092_corrected/valid_2023_2024.jsonl \
  --output_dir "$OUTPUT_DIR" \
  --max_seq_length 2048 \
  --num_train_epochs 2 \
  --learning_rate 2e-4 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 1 \
  --logging_steps 20 \
  --eval-steps 1000 \
  --save_steps 200 \
  --completion-only-loss \
  --state-multipliers written=4,active=2,price_pass=4 \
  >> "$LOG_FILE" 2>&1

echo training_complete > "$STATUS_FILE"
