#!/bin/bash
# Environment variables for IntentRL
# Usage: source ./bin/env.sh

# Activate conda environment
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)"
else
    eval "$(/opt/conda/bin/conda shell.bash hook)"
fi
conda activate torch_vllm

# Python path
export PYTHONPATH='src/'

# Hydra settings
export HYDRA_FULL_ERROR=1
# Resolve the repo root so Hydra can find config/ from any entrypoint
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export INTENTRL_CONFIG_PATH="${REPO_ROOT}/config"

# Accelerate settings
export ACCELERATE_LOG_LEVEL=WARNING

# Tokenizer settings
export TOKENIZERS_PARALLELISM=false

# vLLM settings
export VLLM_LOGGING_LEVEL=WARNING

# Wandb settings
export WANDB_INIT_TIMEOUT=300
export WANDB_HTTP_TIMEOUT=300
# Set WANDB_DIR to a writable location if needed
# export WANDB_DIR=/path/to/wandb/

# HuggingFace settings
# export HF_TOKEN="your_hf_token_here"
# export HF_HOME=/path/to/hf/cache

# Cache settings (uncomment and modify as needed)
# export CACHE_ROOT=/cache
# export PIP_CACHE_DIR=$CACHE_ROOT/pip
# export CONDA_PKGS_DIRS=$CACHE_ROOT/conda_pkgs
# export TORCH_HOME=$CACHE_ROOT/torch
# export NLTK_DATA=$CACHE_ROOT/nltk_data

echo "IntentRL environment loaded."
echo "PYTHONPATH=$PYTHONPATH"
