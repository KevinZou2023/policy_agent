#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LLM_PYTHON="${LLM_PYTHON:-/home/vincent/miniconda3/envs/policy-vllm-311/bin/python}"
AGENT_PYTHON="${AGENT_PYTHON:-/home/vincent/miniconda3/envs/policy-agent-312/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/d/models/Qwen2.5-7B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-$ROOT/runs/llm_admission_lora/policy_gate_robust_2023_2024h1_gain150_cap100_e1}"
OLD_ADAPTER_PATH="${OLD_ADAPTER_PATH:-$ROOT/runs/llm_admission_lora/policy_gate_fixed_2023_2024h1_gain150_cap100_e2}"
SOURCE="${SOURCE:-$ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/oos_with_june_warmup.jsonl}"
ROBUSTNESS_CANDIDATES="${ROBUSTNESS_CANDIDATES:-$ROOT/outputs/llm_admission/robustness_mvp/oos_2024h2_all_scenarios.jsonl}"
OUT="${OUT:-$ROOT/outputs/llm_admission/robustness_economic}"
STATUS="$OUT/status.txt"
LOG="$OUT/queue.log"
CUDA13_LIB="/home/vincent/miniconda3/envs/policy-vllm-311/lib/python3.11/site-packages/nvidia/cu13/lib"
mkdir -p "$OUT"
exec >>"$LOG" 2>&1
printf 'running %s pid=%s stage=preparing\n' "$(date --iso-8601=seconds)" "$$" >"$STATUS"

finish() {
  code=$?
  if [[ $code -eq 0 ]]; then
    printf 'complete %s exit_code=0\n' "$(date --iso-8601=seconds)" >"$STATUS"
  else
    printf 'failed %s exit_code=%s\n' "$(date --iso-8601=seconds)" "$code" >"$STATUS"
  fi
}
trap finish EXIT

run_model_rollout() {
  local input_path="$1"
  local output_path="$2"
  VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${CUDA13_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "$LLM_PYTHON" "$ROOT/scripts/infer_llm_admission.py" \
    --backend vllm \
    --model_name_or_path "$MODEL_PATH" \
    --adapter_path "$ADAPTER_PATH" \
    --input "$input_path" \
    --output "$output_path" \
    --use-model-target-exposure \
    --batch-size 128 \
    --max-model-len 1536 \
    --max_new_tokens 192 \
    --gpu-memory-utilization 0.85 \
    --vllm-enforce-eager \
    --rollout-state \
    --resume
}

run_old_robustness_inference() {
  local output_path="$1"
  VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${CUDA13_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "$LLM_PYTHON" "$ROOT/scripts/infer_llm_admission.py" \
    --backend vllm \
    --model_name_or_path "$MODEL_PATH" \
    --adapter_path "$OLD_ADAPTER_PATH" \
    --input "$ROBUSTNESS_CANDIDATES" \
    --output "$output_path" \
    --use-model-target-exposure \
    --batch-size 128 \
    --max-model-len 1536 \
    --max_new_tokens 192 \
    --gpu-memory-utilization 0.85 \
    --vllm-enforce-eager \
    --resume
}

run_backtests() {
  local predictions="$1"
  local output_root="$2"
  local arm="$3"
  "$AGENT_PYTHON" "$ROOT/scripts/run_llm_admission_prediction_backtest.py" \
    --predictions "$predictions" \
    --output-dir "$output_root/2024h2" \
    --start-date 2024-07-01 \
    --end-date 2024-12-31 \
    --arm-name "$arm"
  "$AGENT_PYTHON" "$ROOT/scripts/run_llm_admission_prediction_backtest.py" \
    --predictions "$predictions" \
    --output-dir "$output_root/2025" \
    --start-date 2025-01-01 \
    --end-date 2025-12-31 \
    --arm-name "$arm"
}

echo "[$(date --iso-8601=seconds)] Starting clean OOS rollout"
mkdir -p "$OUT/clean"
printf 'running %s pid=%s stage=clean_model_rollout\n' "$(date --iso-8601=seconds)" "$$" >"$STATUS"
run_model_rollout "$SOURCE" "$OUT/clean/robust_predictions_rollout.csv"

printf 'running %s pid=%s stage=clean_fixed_rollout\n' "$(date --iso-8601=seconds)" "$$" >"$STATUS"
"$AGENT_PYTHON" "$ROOT/scripts/build_fixed_gate_rollout_predictions.py" \
  --input "$SOURCE" \
  --output "$OUT/clean/fixed_predictions_rollout.csv"

printf 'running %s pid=%s stage=clean_backtests\n' "$(date --iso-8601=seconds)" "$$" >"$STATUS"
run_backtests "$OUT/clean/robust_predictions_rollout.csv" "$OUT/clean/backtest_robust" "robust_clean_rollout"
run_backtests "$OUT/clean/fixed_predictions_rollout.csv" "$OUT/clean/backtest_fixed" "aggressive_fixed_clean_rollout"

old_dir="$OUT/old_qwen_robustness"
old_predictions="$old_dir/predictions.csv"
mkdir -p "$old_dir"
printf 'running %s pid=%s stage=old_qwen_robustness_inference\n' "$(date --iso-8601=seconds)" "$$" >"$STATUS"
run_old_robustness_inference "$old_predictions"

printf 'running %s pid=%s stage=old_qwen_robustness_evaluation\n' "$(date --iso-8601=seconds)" "$$" >"$STATUS"
"$AGENT_PYTHON" "$ROOT/scripts/eval_llm_admission_robustness.py" \
  --candidates "$ROBUSTNESS_CANDIDATES" \
  --predictions "$old_predictions" \
  --prediction-name clean_qwen \
  --output "$old_dir/metrics.json"
"$AGENT_PYTHON" "$ROOT/scripts/eval_llm_admission_robustness.py" \
  --candidates "$ROBUSTNESS_CANDIDATES" \
  --predictions "$old_predictions" \
  --prediction-name clean_qwen \
  --target-tolerance 0.01 \
  --output "$old_dir/metrics_tol1pp.json"
"$AGENT_PYTHON" "$ROOT/scripts/eval_llm_admission_robustness.py" \
  --candidates "$ROBUSTNESS_CANDIDATES" \
  --predictions "$old_predictions" \
  --prediction-name clean_qwen \
  --target-tolerance 0.02 \
  --output "$old_dir/metrics_tol2pp.json"

echo "[$(date --iso-8601=seconds)] Robust return and old-Qwen comparison queue completed"
