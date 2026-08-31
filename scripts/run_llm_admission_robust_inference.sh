#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/home/vincent/miniconda3/envs/policy-vllm-311/bin/python}"
MODEL_PATH="${MODEL_PATH:-/mnt/d/models/Qwen2.5-7B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-${ROOT_DIR}/runs/llm_admission_lora/policy_gate_robust_2023_2024h1_gain150_cap100_e1}"
INPUT_PATH="${INPUT_PATH:-${ROOT_DIR}/outputs/llm_admission/robustness_mvp/oos_2024h2_all_scenarios.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/llm_admission/robustness_mvp}"
OUTPUT_CSV="${OUTPUT_CSV:-${OUTPUT_DIR}/full_qwen_robust_predictions.csv}"
OUTPUT_JSONL="${OUTPUT_JSONL:-${OUTPUT_DIR}/full_qwen_robust_predictions.jsonl}"
LOG_PATH="${LOG_PATH:-${OUTPUT_DIR}/full_qwen_robust_inference.log}"
STATUS_PATH="${STATUS_PATH:-${OUTPUT_DIR}/full_qwen_robust.status}"
CUDA13_LIB="/home/vincent/miniconda3/envs/policy-vllm-311/lib/python3.11/site-packages/nvidia/cu13/lib"

mkdir -p "${OUTPUT_DIR}"
printf 'running %s pid=%s\n' "$(date --iso-8601=seconds)" "$$" > "${STATUS_PATH}"

set +e
VLLM_USE_V2_MODEL_RUNNER=0 \
VLLM_USE_FLASHINFER_SAMPLER=0 \
LD_LIBRARY_PATH="${CUDA13_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
"${PYTHON}" "${ROOT_DIR}/scripts/infer_llm_admission.py" \
  --backend vllm \
  --model_name_or_path "${MODEL_PATH}" \
  --adapter_path "${ADAPTER_PATH}" \
  --input "${INPUT_PATH}" \
  --output "${OUTPUT_CSV}" \
  --jsonl-output "${OUTPUT_JSONL}" \
  --use-model-target-exposure \
  --batch-size 128 \
  --max-model-len 1536 \
  --max_new_tokens 192 \
  --gpu-memory-utilization 0.85 \
  --vllm-enforce-eager \
  --resume \
  "$@" > "${LOG_PATH}" 2>&1
exit_code=$?
set -e

if [[ ${exit_code} -eq 0 ]]; then
  state="complete"
else
  state="failed"
fi
printf '%s %s exit_code=%s\n' "${state}" "$(date --iso-8601=seconds)" "${exit_code}" > "${STATUS_PATH}"
exit "${exit_code}"
