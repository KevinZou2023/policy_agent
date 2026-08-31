#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${POLICY_LLM_ENV_NAME:-policy-llm-311}"
PYTHON_VERSION="${POLICY_LLM_PYTHON_VERSION:-3.11}"
TORCH_INDEX_URL="${POLICY_LLM_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
WITH_VLLM="${POLICY_LLM_WITH_VLLM:-1}"
USE_CN_MIRRORS="${POLICY_LLM_USE_CN_MIRRORS:-0}"
PIP_INDEX_URL_OVERRIDE="${POLICY_LLM_PIP_INDEX_URL:-}"

if [ "${POLICY_LLM_NO_PROXY:-0}" = "1" ]; then
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi
if [ -n "${POLICY_LLM_PROXY:-}" ]; then
  export HTTP_PROXY="$POLICY_LLM_PROXY"
  export HTTPS_PROXY="$POLICY_LLM_PROXY"
  export http_proxy="$POLICY_LLM_PROXY"
  export https_proxy="$POLICY_LLM_PROXY"
fi

CONDA_CHANNEL_ARGS=()
PIP_INDEX_ARGS=()
if [ "$USE_CN_MIRRORS" = "1" ]; then
  CONDA_CHANNEL_ARGS=(
    --override-channels
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
  )
  PIP_INDEX_URL_OVERRIDE="${PIP_INDEX_URL_OVERRIDE:-https://pypi.tuna.tsinghua.edu.cn/simple}"
fi
if [ -n "$PIP_INDEX_URL_OVERRIDE" ]; then
  PIP_INDEX_ARGS=(--index-url "$PIP_INDEX_URL_OVERRIDE")
fi

if ! command -v conda >/dev/null 2>&1; then
  if [ -x "$HOME/miniconda3/bin/conda" ]; then
    export PATH="$HOME/miniconda3/bin:$PATH"
  else
    echo "conda not found. Install Miniconda or add conda to PATH." >&2
    exit 1
  fi
fi

CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y "${CONDA_CHANNEL_ARGS[@]}" -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi

conda activate "$ENV_NAME"
python -m pip install "${PIP_INDEX_ARGS[@]}" --upgrade pip wheel "setuptools<82"

if [ "${POLICY_LLM_FORCE_TORCH:-0}" = "1" ] || ! python -c "import torch" >/dev/null 2>&1; then
  python -m pip install --upgrade --index-url "$TORCH_INDEX_URL" torch torchvision torchaudio
else
  echo "torch already importable in $ENV_NAME; skipping torch install"
fi
python -m pip install "${PIP_INDEX_ARGS[@]}" --upgrade \
  "transformers>=4.48" \
  "datasets>=2.20" \
  "accelerate>=0.34" \
  "peft>=0.13" \
  "trl>=0.11" \
  "bitsandbytes>=0.44" \
  "huggingface_hub>=0.24" \
  "modelscope>=1.18" \
  "pymongo>=4.6" \
  "pyyaml>=6.0" \
  "pandas>=2.2" \
  "tqdm>=4.66"

if [ "$WITH_VLLM" = "1" ]; then
  python -m pip install "${PIP_INDEX_ARGS[@]}" --upgrade "vllm>=0.6"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${POLICY_AGENT_PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
if [ -f "$PROJECT_DIR/pyproject.toml" ]; then
  python -m pip install -e "$PROJECT_DIR"
fi

python - <<'PY'
import torch
print("python_env_ok")
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device0", torch.cuda.get_device_name(0))
PY
