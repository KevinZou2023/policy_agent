#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_PY="${TRAIN_PY:-/home/vincent/miniconda3/envs/policy-llm-311/bin/python}"
VLLM_PY="${VLLM_PY:-/home/vincent/miniconda3/envs/policy-vllm-311/bin/python}"
AGENT_PY="${AGENT_PY:-/home/vincent/miniconda3/envs/policy-agent-312/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/d/models/Qwen2.5-7B-Instruct}"
DATA_ROOT="$ROOT/outputs/llm_admission/student_prior_ablation"
REFERENCE_TRAIN="$ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/train_full.jsonl"
RUN_ROOT="$ROOT/runs/llm_admission_lora"
LOG="$DATA_ROOT/queue.log"
STATUS="$DATA_ROOT/queue.status"
PID_FILE="$DATA_ROOT/queue.pid"
CUDA13_LIB="/home/vincent/miniconda3/envs/policy-vllm-311/lib/python3.11/site-packages/nvidia/cu13/lib"
IFS=',' read -r -a VARIANTS <<<"${VARIANTS_CSV:-no_decaying_state,no_cash_h}"

mkdir -p "$DATA_ROOT"
exec >>"$LOG" 2>&1
echo "$$" >"$PID_FILE"

set_status() {
  printf 'running %s pid=%s variant=%s stage=%s\n' "$(date -Is)" "$$" "$1" "$2" >"$STATUS"
}

finish() {
  code=$?
  if [[ $code -eq 0 ]]; then
    printf 'complete %s exit_code=0\n' "$(date -Is)" >"$STATUS"
  else
    printf 'failed %s exit_code=%s\n' "$(date -Is)" "$code" >"$STATUS"
  fi
}
trap finish EXIT

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"

train_clean() {
  local variant="$1"
  local data="$DATA_ROOT/$variant"
  local output="$RUN_ROOT/finpolicy_${variant}_clean_e2"
  local resume_args=()
  if [[ -f "$output/adapter_model.safetensors" ]]; then
    echo "[$(date -Is)] clean adapter already complete: $output"
    return
  fi
  local checkpoints=("$output"/checkpoint-*)
  if [[ -d "${checkpoints[0]}" ]]; then
    resume_args=(--resume-from-checkpoint auto)
  fi
  mkdir -p "$output"
  set_status "$variant" clean_training
  echo "[$(date -Is)] Starting matched clean training for $variant"
  "$TRAIN_PY" -u "$ROOT/scripts/train_llm_admission_lora.py" \
    --model_name_or_path "$MODEL_PATH" \
    --train_file "$data/train_full.jsonl" \
    --valid_file "$data/valid.jsonl" \
    --output_dir "$output" \
    --max_seq_length 1536 \
    --num_train_epochs 2 \
    --learning_rate 0.0002 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --completion-only-loss \
    --logging_steps 20 \
    --eval-steps 400 \
    --save_steps 200 \
    --save-total-limit 3 \
    --state-multipliers written=4,active=2,price_pass=4 \
    --state-multiplier-reference-file "$REFERENCE_TRAIN" \
    "${resume_args[@]}"
}

train_robust() {
  local variant="$1"
  local data="$DATA_ROOT/$variant"
  local clean="$RUN_ROOT/finpolicy_${variant}_clean_e2"
  local output="$RUN_ROOT/finpolicy_${variant}_robust_e1"
  local adapter_args=(--init-adapter "$clean")
  if [[ -f "$output/adapter_model.safetensors" ]]; then
    echo "[$(date -Is)] robust adapter already complete: $output"
    return
  fi
  local checkpoints=("$output"/checkpoint-*)
  if [[ -d "${checkpoints[0]}" ]]; then
    adapter_args=(--resume-from-checkpoint auto)
  fi
  mkdir -p "$output"
  set_status "$variant" robust_training
  echo "[$(date -Is)] Starting matched robust training for $variant"
  "$TRAIN_PY" -u "$ROOT/scripts/train_llm_admission_lora.py" \
    --model_name_or_path "$MODEL_PATH" \
    "${adapter_args[@]}" \
    --train_file "$data/train_augmented.jsonl" \
    --valid_file "$data/valid.jsonl" \
    --output_dir "$output" \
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
}

run_inference() {
  local adapter="$1"
  local input="$2"
  local output="$3"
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
    --rollout-state \
    --resume
}

evaluate_variant() {
  local variant="$1"
  local data="$DATA_ROOT/$variant"
  local adapter="$RUN_ROOT/finpolicy_${variant}_robust_e1"
  local results="$data/results"
  local clean_predictions="$results/predictions_clean_rollout.csv"
  local robust_predictions="$results/predictions_robust_autonomous.csv"
  mkdir -p "$results"

  set_status "$variant" clean_autonomous_inference
  echo "[$(date -Is)] Starting clean autonomous inference for $variant"
  run_inference "$adapter" "$data/oos_with_june_warmup.jsonl" "$clean_predictions"

  set_status "$variant" strict_2025_backtest
  "$AGENT_PY" "$ROOT/scripts/run_llm_admission_prediction_backtest.py" \
    --predictions "$clean_predictions" \
    --output-dir "$results/backtest_2025" \
    --start-date 2025-01-01 \
    --end-date 2025-12-31 \
    --arm-name "finpolicy_${variant}_robust_rollout" \
    --bases 'B&H,MR,TREND,DEFENSIVE,CASH'

  set_status "$variant" clean_teacher_fidelity
  "$AGENT_PY" "$ROOT/scripts/eval_llm_admission_distill.py" \
    --truth-file "$data/truth_2024h2_all.jsonl" \
    --predictions "$clean_predictions" \
    --output "$results/teacher_fidelity_2024h2.json"

  set_status "$variant" corrupted_autonomous_inference
  echo "[$(date -Is)] Starting corrupted autonomous inference for $variant"
  run_inference "$adapter" "$data/oos_2024h2_all_scenarios.jsonl" "$robust_predictions"

  set_status "$variant" corrupted_autonomous_evaluation
  "$AGENT_PY" "$ROOT/scripts/eval_llm_admission_robustness.py" \
    --candidates "$data/oos_2024h2_all_scenarios.jsonl" \
    --predictions "$robust_predictions" \
    --prediction-name "finpolicy_${variant}_robust_autonomous" \
    --output "$results/autonomous_robustness.json" \
    --target-tolerance 0.01 \
    --state-mode autonomous_rollout
}

echo "[$(date -Is)] student prior-ablation queue started"
for variant in "${VARIANTS[@]}"; do
  train_clean "$variant"
  train_robust "$variant"
  evaluate_variant "$variant"
done
echo "[$(date -Is)] student prior-ablation queue completed"
