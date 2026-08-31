#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${POLICY_LLM_MODEL_DIR:-/mnt/d/models/Qwen2.5-7B-Instruct}"
HOST="${POLICY_LLM_HOST:-127.0.0.1}"
PORT="${POLICY_LLM_PORT:-8000}"
MAX_MODEL_LEN="${POLICY_LLM_MAX_MODEL_LEN:-4096}"
API_KEY="${POLICY_LLM_API_KEY:-policy-local}"
GPU_MEMORY_UTILIZATION="${POLICY_LLM_GPU_MEMORY_UTILIZATION:-0.92}"
MAX_NUM_SEQS="${POLICY_LLM_MAX_NUM_SEQS:-16}"
SERVED_MODEL_NAME="${POLICY_LLM_SERVED_MODEL_NAME:-Qwen2.5-7B-Instruct}"

# vLLM 0.25's V2 runner requires CUDA UVA, which is not exposed by the
# current WSL GPU bridge.  The V1 runner is fully compatible here.  The
# bundled FlashInfer sampler also mis-detects Blackwell when PyTorch reports
# CUDA 12.8, so use vLLM's native sampler while retaining FlashAttention.
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

# The policy-vllm environment vendors the CUDA 13 runtime beside the Python
# package rather than in the global loader path.
VLLM_ENV_PREFIX="${CONDA_PREFIX:-}"
if [[ -n "$VLLM_ENV_PREFIX" && -d "$VLLM_ENV_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib" ]]; then
  export LD_LIBRARY_PATH="$VLLM_ENV_PREFIX/lib/python3.11/site-packages/nvidia/cu13/lib:$VLLM_ENV_PREFIX/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
fi

exec vllm serve "$MODEL_DIR" \
  --host "$HOST" \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --enable-prefix-caching \
  --generation-config vllm \
  --safetensors-load-strategy prefetch
