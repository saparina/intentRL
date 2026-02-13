#!/bin/bash
# SFT training on AbgCoQA (same as GRPO but SFT, one config).
# Grouping is in the config; no extra args.
# Usage: ./bin/experiments/sft_abgcoqa.sh [MODEL] [EPOCHS]
#
# Examples:
#   ./bin/experiments/sft_abgcoqa.sh                    # Qwen3, 5 epochs
#   ./bin/experiments/sft_abgcoqa.sh qwen3 5
#   ./bin/experiments/sft_abgcoqa.sh llama3 3

set -e

# Parse arguments
MODEL=${1:-"qwen3"}
EPOCHS=${2:-5}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/sft_abgcoqa"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

echo "=== SFT Training: AbgCoQA ==="
echo "Model: ${MODEL}"
echo "Epochs: ${EPOCHS}"
echo "Log file: ${LOG_FILE}"
echo ""

CONFIG="abgcoqa_sft"
MODEL_OVERRIDE=""
case ${MODEL} in
    llama3|llama)
        MODEL_OVERRIDE="model=llama3.1_8b"
        ;;
    gemma3|gemma)
        MODEL_OVERRIDE="model=gemma3_4b_instruct"
        ;;
    qwen|qwen3)
        MODEL_OVERRIDE=""
        ;;
    *)
        MODEL_OVERRIDE=""
        ;;
esac

echo "Using config: ${CONFIG}"
echo ""

echo "Starting SFT training (grouping from config)..."
echo "Output will be saved to: ${LOG_FILE}"
echo "----------------------------------------"

python -m intentrl.service.sft.intent_sft \
    --config-name ${CONFIG} \
    mode.num_train_epochs=${EPOCHS} \
    ${MODEL_OVERRIDE} \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=== Training Complete ==="
echo "Log saved to: ${LOG_FILE}"
