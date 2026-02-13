#!/bin/bash
# Ablation: No Grouping (no curriculum/balanced batching)
# Usage: ./bin/experiments/ablation_no_grouping.sh [ambrosia|abgcoqa] [MODE] [NUM_GPUS]
#
# Examples:
#   ./bin/experiments/ablation_no_grouping.sh ambrosia             # Ambrosia no grouping
#   ./bin/experiments/ablation_no_grouping.sh abgcoqa              # AbgCoQA no grouping
#   ./bin/experiments/ablation_no_grouping.sh ambrosia colocate 4  # With options

set -e

# Parse arguments
DATASET=${1:-"ambrosia"}
MODE=${2:-"colocate"}
NUM_GPUS=${3:-4}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/ablation_no_grouping"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${DATASET}_$(date +%Y%m%d_%H%M%S).log"

echo "=== Ablation: No Grouping ==="
echo "Dataset: ${DATASET}"
echo "Mode: ${MODE}"
echo "GPUs: ${NUM_GPUS}"
echo "Log file: ${LOG_FILE}"
echo ""

# Select config based on dataset
case ${DATASET} in
    ambrosia)
        CONFIG="ambrosia_grpo_no_grouping"
        ;;
    abgcoqa)
        CONFIG="abgcoqa_grpo_no_grouping"
        ;;
    *)
        echo "Error: Unknown dataset '${DATASET}'. Use 'ambrosia' or 'abgcoqa'."
        exit 1
        ;;
esac

echo "Using config: ${CONFIG}"
echo ""

# Build GPU list
GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))

if [ "${MODE}" == "colocate" ]; then
    echo "Starting ablation training in colocate mode..."
    echo "Output will be saved to: ${LOG_FILE}"
    echo "----------------------------------------"
    
    CUDA_VISIBLE_DEVICES=${GPU_LIST} accelerate launch \
        --config_file bin/accelerate.yaml \
        --num_processes=${NUM_GPUS} \
        src/intentrl/service/grpo/intent_grpo.py \
        --config-name ${CONFIG} \
        2>&1 | tee "${LOG_FILE}"

elif [ "${MODE}" == "server" ]; then
    echo "Starting ablation training in server mode..."
    echo "Make sure vLLM server is running first."
    echo "Output will be saved to: ${LOG_FILE}"
    echo "----------------------------------------"
    
    TRAIN_GPU_START=2
    TRAIN_GPU_END=$((TRAIN_GPU_START + NUM_GPUS - 1))
    TRAIN_GPU_LIST=$(seq -s, ${TRAIN_GPU_START} ${TRAIN_GPU_END})
    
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
