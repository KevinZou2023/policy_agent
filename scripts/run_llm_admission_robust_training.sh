#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/vincent/miniconda3/envs/policy-llm-311/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/d/models/Qwen2.5-7B-Instruct}"
INIT_ADAPTER="${INIT_ADAPTER:-$ROOT/runs/llm_admission_lora/policy_gate_fixed_2023_2024h1_gain150_cap100_e2}"
TRAIN_FILE="${TRAIN_FILE:-$ROOT/outputs/llm_admission/robustness_mvp/train_augmented.jsonl}"
VALID_FILE="${VALID_FILE:-$ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/valid.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/runs/llm_admission_lora/policy_gate_robust_2023_2024h1_gain150_cap100_e1}"
RUN_DIR="${RUN_DIR:-$ROOT/outputs/llm_admission/robustness_mvp}"
LOG_FILE="${LOG_FILE:-$RUN_DIR/qwen_robust_training.log}"
PID_FILE="${PID_FILE:-$RUN_DIR/qwen_robust_training.pid}"
STATUS_FILE="${STATUS_FILE:-$RUN_DIR/qwen_robust_training.status}"

mkdir -p "$RUN_DIR" "$OUTPUT_DIR"
exec >>"$LOG_FILE" 2>&1
echo "$$" > "$PID_FILE"
echo "running $(date -Is) pid=$$" > "$STATUS_FILE"

finish() {
  code=$?
  if [[ $code -eq 0 ]]; then
    echo "complete $(date -Is) exit_code=0" > "$STATUS_FILE"
  else
    echo "failed $(date -Is) exit_code=$code" > "$STATUS_FILE"
  fi
}
trap finish EXIT

adapter_args=(--init-adapter "$INIT_ADAPTER")
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  adapter_args=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

echo "[$(date -Is)] Starting robust PolicyGate-L training"
echo "train_file=$TRAIN_FILE"
echo "valid_file=$VALID_FILE"
echo "output_dir=$OUTPUT_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"

"$PYTHON_BIN" -u "$ROOT/scripts/train_llm_admission_lora.py" \
  --model_name_or_path "$MODEL_PATH" \
  "${adapter_args[@]}" \
  --train_file "$TRAIN_FILE" \
  --valid_file "$VALID_FILE" \
  --output_dir "$OUTPUT_DIR" \
  --max_seq_length 1280 \
  --num_train_epochs 1 \
  --learning_rate 0.00008 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 24 \
  --gradient_accumulation_steps 1 \
  --completion-only-loss \
  --logging_steps 20 \
  --eval-steps 500 \
  --save_steps 250 \
  --save-total-limit 3

echo "[$(date -Is)] Robust PolicyGate-L training completed"
