#!/bin/bash
# GRPO training on AbgCoQA dataset
# Usage: ./bin/experiments/grpo_abgcoqa.sh [colocate|server] [MODEL] [NUM_GPUS]
#
# Examples:
#   ./bin/experiments/grpo_abgcoqa.sh colocate                     # Colocate mode with Qwen3
#   ./bin/experiments/grpo_abgcoqa.sh colocate qwen3 4             # Colocate with 4 GPUs
#   ./bin/experiments/grpo_abgcoqa.sh server                       # Server mode (start vllm first)

set -e

# Parse arguments
MODE=${1:-"colocate"}
MODEL=${2:-"qwen3"}
NUM_GPUS=${3:-4}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/grpo_abgcoqa"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

echo "=== GRPO Training: AbgCoQA ==="
echo "Mode: ${MODE}"
echo "Model: ${MODEL}"
echo "GPUs: ${NUM_GPUS}"
echo "Log file: ${LOG_FILE}"
echo ""

# Select config based on model
case ${MODEL} in
    llama3|llama)
        CONFIG="abgcoqa_grpo"
        MODEL_OVERRIDE="model=llama3.1_8b"
        ;;
    gemma3|gemma)
        CONFIG="abgcoqa_grpo"
        MODEL_OVERRIDE="model=gemma3_4b"
        ;;
    qwen|qwen3)
        CONFIG="abgcoqa_grpo"
        MODEL_OVERRIDE=""
        ;;
    *)
        CONFIG="abgcoqa_grpo"
        MODEL_OVERRIDE=""
        ;;
esac

echo "Using config: ${CONFIG}"
echo ""

# Build GPU list (0,1,2,3 for 4 GPUs)
GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))

if [ "${MODE}" == "colocate" ]; then
    echo "Starting GRPO training in colocate mode..."
    echo "Output will be saved to: ${LOG_FILE}"
    echo "----------------------------------------"
    
    CUDA_VISIBLE_DEVICES=${GPU_LIST} accelerate launch \
        --config_file bin/accelerate.yaml \
        --num_processes=${NUM_GPUS} \
        src/intentrl/service/grpo/intent_grpo.py \
        --config-name ${CONFIG} \
        ${MODEL_OVERRIDE} \
        2>&1 | tee "${LOG_FILE}"

elif [ "${MODE}" == "server" ]; then
    echo "Starting GRPO training in server mode..."
    echo "Make sure vLLM server is running: ./bin/vllm_server.sh MODEL PORT GPU_IDS"
    echo "Output will be saved to: ${LOG_FILE}"
    
    # For server mode, use different GPU range (offset by vLLM server GPUs)
    TRAIN_GPU_START=1
    TRAIN_GPU_END=$((TRAIN_GPU_START + NUM_GPUS - 1))
    TRAIN_GPU_LIST=$(seq -s, ${TRAIN_GPU_START} ${TRAIN_GPU_END})
    
    echo "Training GPUs: ${TRAIN_GPU_LIST}"
    echo "----------------------------------------"
    
    CUDA_VISIBLE_DEVICES=${TRAIN_GPU_LIST} accelerate launch \
        --config_file bin/accelerate.yaml \
        --num_processes=${NUM_GPUS} \
        src/intentrl/service/grpo/intent_grpo.py \
        --config-name ${CONFIG} \
        ${MODEL_OVERRIDE} \
        mode.vllm_mode="server" \
        mode.vllm_server_url="http://localhost:14000/v1" \
        2>&1 | tee "${LOG_FILE}"

else
    echo "Error: Unknown mode '${MODE}'. Use 'colocate' or 'server'."
    exit 1
fi

echo ""
echo "=== Training Complete ==="
echo "Log saved to: ${LOG_FILE}"
