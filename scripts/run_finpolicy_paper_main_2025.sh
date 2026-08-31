#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

VLLM_PYTHON="${VLLM_PYTHON:-/home/vincent/miniconda3/envs/policy-vllm-311/bin/python}"
AGENT_PYTHON="${AGENT_PYTHON:-/home/vincent/miniconda3/envs/policy-agent-312/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/d/models/Qwen2.5-7B-Instruct}"
CLEAN_ADAPTER="${CLEAN_ADAPTER:-$PROJECT_ROOT/runs/llm_admission_lora/policy_gate_fixed_2023_2024h1_gain150_cap100_e2}"
SOURCE="${SOURCE:-$PROJECT_ROOT/outputs/llm_admission/fixed_gain150_cap100_train2023_2024h1/oos_with_june_warmup.jsonl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/llm_admission/paper_main_2025}"
CUDA13_LIB="/home/vincent/miniconda3/envs/policy-vllm-311/lib/python3.11/site-packages/nvidia/cu13/lib"

mkdir -p "$OUTPUT_ROOT"

run_inference() {
  local output_path="$1"
  shift
  VLLM_USE_V2_MODEL_RUNNER=0 \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  LD_LIBRARY_PATH="${CUDA13_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "$VLLM_PYTHON" scripts/infer_llm_admission.py \
    --backend vllm \
    --model_name_or_path "$MODEL_PATH" \
    --input "$SOURCE" \
    --output "$output_path" \
    --use-model-target-exposure \
    --batch-size 128 \
    --max-model-len 1536 \
    --max_new_tokens 512 \
    --gpu-memory-utilization 0.85 \
    --vllm-enforce-eager \
    --rollout-state \
    --resume \
    "$@"
}

run_inference "$OUTPUT_ROOT/prompt_only_predictions_rollout.csv" --prompt-only
run_inference "$OUTPUT_ROOT/clean_sft_predictions_rollout.csv" --adapter_path "$CLEAN_ADAPTER"

"$AGENT_PYTHON" scripts/run_llm_admission_prediction_backtest.py \
  --predictions "$OUTPUT_ROOT/prompt_only_predictions_rollout.csv" \
  --output-dir "$OUTPUT_ROOT/backtest_prompt/2025" \
  --start-date 2025-01-01 \
  --end-date 2025-12-31 \
  --arm-name prompt_only_rollout

"$AGENT_PYTHON" scripts/run_llm_admission_prediction_backtest.py \
  --predictions "$OUTPUT_ROOT/clean_sft_predictions_rollout.csv" \
  --output-dir "$OUTPUT_ROOT/backtest_clean/2025" \
  --start-date 2025-01-01 \
  --end-date 2025-12-31 \
  --arm-name clean_sft_rollout

"$AGENT_PYTHON" scripts/build_finpolicy_paper_tables.py --output-dir "$OUTPUT_ROOT"
