#!/bin/bash
# Start vLLM server for server mode training
# Usage: ./bin/vllm_server.sh MODEL_PATH PORT [GPU_IDS] [TENSOR_PARALLEL_SIZE] [DATA_PARALLEL_SIZE]
#
# Examples:
#   ./bin/vllm_server.sh Qwen/Qwen3-4B-Instruct-2507 14000
#   ./bin/vllm_server.sh Qwen/Qwen3-4B-Instruct-2507 14000 0,1
#   ./bin/vllm_server.sh meta-llama/Llama-3.1-8B-Instruct 14000 0,1 1 2

set -e

# Parse arguments
MODEL_PATH=${1:-"Qwen/Qwen3-4B-Instruct-2507"}
PORT=${2:-14000}
GPU_IDS=${3:-"0"}
TENSOR_PARALLEL_SIZE=${4:-1}
DATA_PARALLEL_SIZE=${5:-1}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/vllm_server_$(date +%Y%m%d_%H%M%S).log"

echo "=== vLLM Server ==="
echo "Model: ${MODEL_PATH}"
echo "Port: ${PORT}"
echo "GPUs: ${GPU_IDS}"
echo "Tensor Parallel Size: ${TENSOR_PARALLEL_SIZE}"
echo "Data Parallel Size: ${DATA_PARALLEL_SIZE}"
echo "Log file: ${LOG_FILE}"
echo ""

# Function to check if vLLM server is ready
wait_for_vllm_server() {
    local port=$1
    local max_attempts=60
    local attempt=0
    
    echo "Waiting for vLLM server to be ready on port ${port}..."
    
    while [ $attempt -lt $max_attempts ]; do
        if curl -s "http://localhost:${port}/health" > /dev/null 2>&1; then
            echo "vLLM server is ready!"
            return 0
        fi
        
        # Alternative check using ss if curl doesn't work
        if command -v ss >/dev/null 2>&1; then
            if ss -tlnp | grep ":${port} " > /dev/null 2>&1; then
                echo "vLLM server is listening on port ${port}. Testing connection..."
                sleep 2
                if curl -s "http://localhost:${port}/health" > /dev/null 2>&1; then
                    echo "vLLM server is ready!"
                    return 0
                fi
            fi
        fi
        
        echo "Attempt $((attempt + 1))/${max_attempts}: Server not ready yet, waiting..."
        sleep 30
        attempt=$((attempt + 1))
    done
    
    echo "ERROR: vLLM server failed to start within expected time"
    return 1
}

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "Cleaning up..."
    if [ ! -z "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping vLLM server (PID: $SERVER_PID)"
        kill $SERVER_PID
        wait $SERVER_PID 2>/dev/null || true
    fi
    exit
}

# Set up signal handlers
trap cleanup INT TERM

echo "Starting vLLM server..."
echo "Server logs will be written to: ${LOG_FILE}"

CUDA_VISIBLE_DEVICES=${GPU_IDS} trl vllm-serve \
    --model "${MODEL_PATH}" \
    --gpu_memory_utilization 0.9 \
    --tensor_parallel_size ${TENSOR_PARALLEL_SIZE} \
    --data_parallel_size ${DATA_PARALLEL_SIZE} \
    --port ${PORT} \
    --max_model_len 20000 \
    >> "${LOG_FILE}" 2>&1 &

SERVER_PID=$!
echo "vLLM server started with PID: ${SERVER_PID}"
echo ""
echo "To monitor logs, run:"
echo "  tail -f ${LOG_FILE}"
echo ""

# Wait for server to be ready
if ! wait_for_vllm_server ${PORT}; then
    echo "Failed to start vLLM server. Check logs: ${LOG_FILE}"
    cleanup
    exit 1
fi

echo ""
echo "=== vLLM Server Running ==="
echo "Server PID: ${SERVER_PID}"
echo "Port: ${PORT}"
echo ""
echo "To stop the server, press Ctrl+C or run:"
echo "  kill ${SERVER_PID}"
echo ""

# Keep script running to maintain server
echo "Server is running. Press Ctrl+C to stop."
wait $SERVER_PID
