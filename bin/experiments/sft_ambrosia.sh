#!/bin/bash
# SFT training on Ambrosia (same datasets as GRPO, SFT instead of GRPO).
# Two variants: interpretations+answers (default) or answers-only.
# Usage: ./bin/experiments/sft_ambrosia.sh [VARIANT] [MODEL] [EPOCHS]
#
# Examples:
#   ./bin/experiments/sft_ambrosia.sh                              # interpr_answers, Qwen3, 5 epochs
#   ./bin/experiments/sft_ambrosia.sh interpr_answers qwen3 5      # same
#   ./bin/experiments/sft_ambrosia.sh answers_only qwen3 5          # answers-only SFT
#   ./bin/experiments/sft_ambrosia.sh interpr_answers llama3 3    # Llama3

set -e

# Parse arguments
VARIANT=${1:-"interpr_answers"}   # interpr_answers | answers_only
MODEL=${2:-"qwen3"}
EPOCHS=${3:-5}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/sft_ambrosia"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${VARIANT}_$(date +%Y%m%d_%H%M%S).log"

echo "=== SFT Training: Ambrosia ==="
echo "Variant: ${VARIANT}"
echo "Model: ${MODEL}"
echo "Epochs: ${EPOCHS}"
echo "Log file: ${LOG_FILE}"
echo ""

# Config: variant then model
case ${VARIANT} in
    interpr_answers|interp)
        case ${MODEL} in
            qwen|qwen3)
                CONFIG="ambrosia_sft_text2sql_interpr_answers"
                ;;
            llama3|llama)
                CONFIG="ambrosia_sft_text2sql_interpr_answers_llama3"
                ;;
            gemma3|gemma)
                CONFIG="ambrosia_sft_text2sql_interpr_answers_gemma3"
                ;;
            *)
                CONFIG="ambrosia_sft_text2sql_interpr_answers"
                ;;
        esac
        ;;
    answers_only|answers)
        # One config; override model for non-Qwen
        CONFIG="ambrosia_sft_text2sql"
        MODEL_OVERRIDE=""
        case ${MODEL} in
            llama3|llama)
                MODEL_OVERRIDE="model=llama3.1_8b"
                ;;
            gemma3|gemma)
                MODEL_OVERRIDE="model=gemma3_4b_instruct"
                ;;
            *)
                MODEL_OVERRIDE=""
                ;;
        esac
        ;;
    *)
        echo "Error: Unknown variant '${VARIANT}'. Use 'interpr_answers' or 'answers_only'."
        exit 1
        ;;
esac

# MODEL_OVERRIDE only set for answers_only + non-qwen
if [ -z "${MODEL_OVERRIDE+x}" ]; then
    MODEL_OVERRIDE=""
fi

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
