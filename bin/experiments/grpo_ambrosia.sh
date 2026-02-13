#!/bin/bash
# GRPO training on Ambrosia dataset
# Usage: ./bin/experiments/grpo_ambrosia.sh [colocate|server] [MODEL] [NUM_GPUS]
#
# Examples:
#   ./bin/experiments/grpo_ambrosia.sh colocate                    # Colocate mode with Qwen3 (default)
#   ./bin/experiments/grpo_ambrosia.sh colocate qwen3 4            # Colocate with Qwen3 on 4 GPUs
#   ./bin/experiments/grpo_ambrosia.sh colocate llama3 4           # Use Llama3 instead
#   ./bin/experiments/grpo_ambrosia.sh server                      # Server mode (start vllm first)

set -e

# Parse arguments
MODE=${1:-"colocate"}
MODEL=${2:-"qwen3"}
NUM_GPUS=${3:-4}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/grpo_ambrosia"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

echo "=== GRPO Training: Ambrosia ==="
echo "Mode: ${MODE}"
echo "Model: ${MODEL}"
echo "GPUs: ${NUM_GPUS}"
echo "Log file: ${LOG_FILE}"
echo ""

# Select config based on model
case ${MODEL} in
    qwen|qwen3)
        CONFIG="ambrosia_grpo_colocate"
        ;;
    llama3|llama)
        CONFIG="ambrosia_grpo_colocate_llama3"
        ;;
    gemma3|gemma)
        CONFIG="ambrosia_grpo_colocate_gemma3"
        ;;
    *)
        CONFIG="ambrosia_grpo_colocate"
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
        2>&1 | tee "${LOG_FILE}"

elif [ "${MODE}" == "server" ]; then
    echo "Starting GRPO training in server mode..."
    echo "Make sure vLLM server is running: ./bin/vllm_server.sh MODEL PORT GPU_IDS"
    echo "Output will be saved to: ${LOG_FILE}"
    
    # For server mode, use different GPU range (offset by vLLM server GPUs)
    # Assuming vLLM uses GPU 0 and training uses GPUs 1,2,3,4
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
