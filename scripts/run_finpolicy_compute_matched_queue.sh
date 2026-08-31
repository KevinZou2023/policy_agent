#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_PY="${TRAIN_PY:-/home/vincent/miniconda3/envs/policy-llm-311/bin/python}"
VLLM_PY="${VLLM_PY:-/home/vincent/miniconda3/envs/policy-vllm-311/bin/python}"
AGENT_PY="${AGENT_PY:-/home/vincent/miniconda3/envs/policy-agent-312/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/d/models/Qwen2.5-7B-Instruct}"
INIT_ADAPTER="${INIT_ADAPTER:-$ROOT/runs/llm_admission_lora/policy_gate_fixed_2023_2024h1_gain150_cap100_e2}"
ROBUST_ADAPTER="${ROBUST_ADAPTER:-$ROOT/runs/llm_admission_lora/policy_gate_robust_2023_2024h1_gain150_cap100_e1}"
CONTROL_ADAPTER="${CONTROL_ADAPTER:-$ROOT/runs/llm_admission_lora/policy_gate_clean_compute_matched_2023_2024h1_gain150_cap100_steps1751}"
TRAIN_FILE="$ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train.jsonl"
VALID_FILE="$ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/valid.jsonl"
CLEAN_OOS="$ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/oos_with_june_warmup.jsonl"
ROBUST_OOS="$ROOT/outputs/llm_admission/robustness_mvp/oos_2024h2_all_scenarios.jsonl"
OUT="$ROOT/outputs/llm_admission/compute_matched_clean"
AUTO_OUT="$ROOT/outputs/llm_admission/robustness_autonomous"
LOG="$OUT/queue.log"
STATUS="$OUT/queue.status"
PID_FILE="$OUT/queue.pid"
CUDA13_LIB="/home/vincent/miniconda3/envs/policy-vllm-311/lib/python3.11/site-packages/nvidia/cu13/lib"

mkdir -p "$OUT" "$AUTO_OUT" "$CONTROL_ADAPTER"
exec >>"$LOG" 2>&1
echo "$$" >"$PID_FILE"
echo "running $(date -Is) pid=$$ stage=initializing" >"$STATUS"

finish() {
  code=$?
  if [[ $code -eq 0 ]]; then
    echo "complete $(date -Is) exit_code=0" >"$STATUS"
  else
    echo "failed $(date -Is) exit_code=$code" >"$STATUS"
  fi
}
trap finish EXIT

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"

echo "running $(date -Is) pid=$$ stage=compute_matched_training" >"$STATUS"
"$TRAIN_PY" -u "$ROOT/scripts/train_llm_admission_lora.py" \
  --model_name_or_path "$MODEL_PATH" \
  --init-adapter "$INIT_ADAPTER" \
  --train_file "$TRAIN_FILE" \
  --valid_file "$VALID_FILE" \
  --output_dir "$CONTROL_ADAPTER" \
  --max_seq_length 1280 \
  --num_train_epochs 2 \
  --max-steps 1751 \
  --learning_rate 0.00008 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 24 \
  --gradient_accumulation_steps 1 \
  --completion-only-loss \
  --logging_steps 20 \
  --eval-steps 500 \
  --save_steps 250 \
  --save-total-limit 3

run_inference() {
  local adapter="$1"
  local input="$2"
  local output="$3"
  shift 3
  VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${CUDA13_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "$VLLM_PY" -u "$ROOT/scripts/infer_llm_admission.py" \
    --backend vllm \
    --model_name_or_path "$MODEL_PATH" \
    --adapter_path "$adapter" \
    --input "$input" \
    --output "$output" \
    --use-model-target-exposure \
    --batch-size 128 \
    --max-model-len 1536 \
    --max_new_tokens 192 \
    --gpu-memory-utilization 0.85 \
    --vllm-enforce-eager \
    --resume \
    "$@"
}

CONTROL_CLEAN="$OUT/predictions_clean_rollout.csv"
echo "running $(date -Is) pid=$$ stage=compute_matched_clean_inference" >"$STATUS"
run_inference "$CONTROL_ADAPTER" "$CLEAN_OOS" "$CONTROL_CLEAN" --rollout-state

echo "running $(date -Is) pid=$$ stage=compute_matched_clean_backtest" >"$STATUS"
"$AGENT_PY" "$ROOT/scripts/run_llm_admission_prediction_backtest.py" \
  --predictions "$CONTROL_CLEAN" \
  --output-dir "$OUT/backtest_2025" \
  --start-date 2025-01-01 \
  --end-date 2025-12-31 \
  --arm-name compute_matched_clean_rollout \
  --bases 'B&H,MR,TREND,DEFENSIVE,CASH'

ROBUST_AUTO="$AUTO_OUT/robust_predictions.csv"
echo "running $(date -Is) pid=$$ stage=robust_autonomous_inference" >"$STATUS"
run_inference "$ROBUST_ADAPTER" "$ROBUST_OOS" "$ROBUST_AUTO" --rollout-state

echo "running $(date -Is) pid=$$ stage=robust_autonomous_evaluation" >"$STATUS"
"$AGENT_PY" "$ROOT/scripts/eval_llm_admission_robustness.py" \
  --candidates "$ROBUST_OOS" \
  --predictions "$ROBUST_AUTO" \
  --prediction-name finpolicy_robust_autonomous \
  --output "$AUTO_OUT/robust_metrics.json" \
  --target-tolerance 0.01 \
  --state-mode autonomous_rollout

CONTROL_AUTO="$AUTO_OUT/compute_matched_clean_predictions.csv"
echo "running $(date -Is) pid=$$ stage=compute_matched_autonomous_inference" >"$STATUS"
run_inference "$CONTROL_ADAPTER" "$ROBUST_OOS" "$CONTROL_AUTO" --rollout-state

echo "running $(date -Is) pid=$$ stage=compute_matched_autonomous_evaluation" >"$STATUS"
"$AGENT_PY" "$ROOT/scripts/eval_llm_admission_robustness.py" \
  --candidates "$ROBUST_OOS" \
  --predictions "$CONTROL_AUTO" \
  --prediction-name compute_matched_clean_autonomous \
  --output "$AUTO_OUT/compute_matched_clean_metrics.json" \
  --target-tolerance 0.01 \
  --state-mode autonomous_rollout

echo "[$(date -Is)] compute-matched and autonomous robustness queue completed"
