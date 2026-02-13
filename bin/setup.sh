#!/bin/bash
# One-time environment setup for IntentRL
# Usage: ./bin/setup.sh

set -e

echo "=== IntentRL Environment Setup ==="

# Initialize conda
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)"
else
    eval "$(/opt/conda/bin/conda shell.bash hook)"
fi

# Create conda environment
echo "Creating conda environment 'torch_vllm'..."
conda create -n torch_vllm python=3.12 -y

conda activate torch_vllm

# Install CUDA toolkit
echo "Installing CUDA toolkit..."
conda install -y -c nvidia -c conda-forge cuda-toolkit=12.8
conda install -y -c conda-forge curl

# Upgrade pip and install uv
echo "Installing pip and uv..."
pip install --upgrade pip uv

# Install PyTorch and vLLM
# Pin vLLM to 0.12.0 (latest supported by TRL) and NumPy <2.3 (required by numba)
echo "Installing PyTorch and vLLM..."
pip install torch "vllm==0.12.0" "numpy==2.2.2"

# Install TRL with extras
echo "Installing TRL with liger, peft, vlm..."
uv pip install --system "trl[liger,peft,vlm]==0.27.2" hf_transfer trackio

# Install flash-attention (try multiple wheel versions for compatibility)
echo "Installing flash-attention..."
uv pip install --system https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl || \
uv pip install --system https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl || \
echo "Warning: flash-attention wheel install failed, trying pip install..."

# Install other dependencies
echo "Installing additional dependencies..."
pip install packaging ninja
pip install bitsandbytes accelerate deepspeed
pip install liger-kernel
pip install wandb
pip install func_timeout
pip install jsonlines
pip install sqlglot
pip install sqlparse
pip install hydra-core
pip install rouge_score
pip install sentence-transformers
pip install scipy

# Install NLTK and download punkt tokenizer
echo "Installing NLTK..."
pip install nltk==3.8.1

# Pre-download NLTK data to avoid multi-process races
python - <<'PY'
import nltk
import os
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
PY

# Install pycocoevalcap via conda (has complex dependencies)
echo "Installing pycocoevalcap..."
conda install -y -c conda-forge pycocoevalcap numba || echo "Warning: pycocoevalcap install failed"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To activate the environment, run:"
echo "  conda activate torch_vllm"
echo "  source ./bin/env.sh"
echo ""
echo "Then you can run experiments with:"
echo "  ./bin/experiments/grpo_ambrosia.sh colocate"
