#!/bin/bash
# Run evaluation benchmarks (GPQA, GSM8K, MMLU, MMLU-Pro, MMLU-Redux)
# Usage: ./bin/experiments/eval_benchmarks.sh MODEL_PATH [BENCHMARK] [NUM_GPUS]
#
# Examples:
#   ./bin/experiments/eval_benchmarks.sh Qwen/Qwen3-4B-Instruct-2507                    # All benchmarks
#   ./bin/experiments/eval_benchmarks.sh /path/to/trained/model gpqa                   # GPQA only
#   ./bin/experiments/eval_benchmarks.sh /path/to/model mmlu 4                         # MMLU with 4 GPUs
#   ./bin/experiments/eval_benchmarks.sh /path/to/model all 4                          # All benchmarks
#
# Available benchmarks: gpqa, gsm8k, mmlu, mmlu_pro, mmlu_redux, all

set -e

# Parse arguments
MODEL_PATH=${1:-"Qwen/Qwen3-4B-Instruct-2507"}
BENCHMARK=${2:-"all"}
NUM_GPUS=${3:-4}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/eval_benchmarks"
mkdir -p "${LOG_DIR}"

# Extract model name for output naming
MODEL_NAME=$(basename "${MODEL_PATH}" | tr '/' '_')

echo "=== Evaluation Benchmarks ==="
echo "Model: ${MODEL_PATH}"
echo "Benchmark: ${BENCHMARK}"
echo "GPUs: ${NUM_GPUS}"
echo ""

# Build GPU list
GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))

# Function to run a single benchmark
run_benchmark() {
    local config=$1
    local prompt=$2
    local output_dir=$3
    local output_name=$4
    local fewshot=${5:-5}
    
    local log_file="${LOG_DIR}/${output_name}_$(date +%Y%m%d_%H%M%S).log"
    
    echo "Running ${config}..."
    echo "Output: ${output_dir}/${output_name}"
    echo "Log: ${log_file}"
    echo ""
    
    CUDA_VISIBLE_DEVICES=${GPU_LIST} python src/intentrl/benchmark/run_inference_and_metrics.py \
        --config-name ${config} \
        mode.fewshot_num=${fewshot} \
        user_prompt=${prompt} \
        hardware.gpu.tensor_parallel_size=${NUM_GPUS} \
        mode.pretrained_model_name_or_path="${MODEL_PATH}" \
        mode.output_dir="${output_dir}" \
        mode.output_name="${output_name}" \
        2>&1 | tee "${log_file}"
    
    echo "Completed ${config}"
    echo "----------------------------------------"
}

# GPQA benchmark
run_gpqa() {
    run_benchmark \
        "gpqa_eval" \
        "gpqa_main_cot_n_shot_5" \
        "/data/test_results/gpqa/" \
        "gpqa_${MODEL_NAME}" \
        5
}

# GSM8K benchmark
run_gsm8k() {
    run_benchmark \
        "gsm8k_eval" \
        "gsm8k_cot_5" \
        "/data/test_results/gsm8k/" \
        "gsm8k_${MODEL_NAME}" \
        5
}

# MMLU benchmark
run_mmlu() {
    run_benchmark \
        "mmlu_eval" \
        "mmlu_cot_5" \
        "/data/test_results/mmlu/" \
        "mmlu_${MODEL_NAME}" \
        5
}

# MMLU-Pro benchmark
run_mmlu_pro() {
    run_benchmark \
        "mmlu_pro_eval" \
        "mmlu_pro_cot_5" \
        "/data/test_results/mmlu_pro/" \
        "mmlu_pro_${MODEL_NAME}" \
        5
}

# MMLU-Redux benchmark
run_mmlu_redux() {
    run_benchmark \
        "mmlu_redux_eval" \
        "mmlu_cot_5" \
        "/data/test_results/mmlu_redux/" \
        "mmlu_redux_${MODEL_NAME}" \
        5
}

# Run selected benchmark(s)
case ${BENCHMARK} in
    gpqa)
        run_gpqa
        ;;
    gsm8k)
        run_gsm8k
        ;;
    mmlu)
        run_mmlu
        ;;
    mmlu_pro)
        run_mmlu_pro
        ;;
    mmlu_redux)
        run_mmlu_redux
        ;;
    all)
        echo "Running all benchmarks..."
        echo "========================================="
        run_gpqa
        run_gsm8k
        run_mmlu
        run_mmlu_pro
        run_mmlu_redux
        ;;
    *)
        echo "Error: Unknown benchmark '${BENCHMARK}'."
        echo "Available: gpqa, gsm8k, mmlu, mmlu_pro, mmlu_redux, all"
        exit 1
        ;;
esac

echo ""
echo "=== Evaluation Complete ==="
echo "Results saved to /data/test_results/"
echo "Logs saved to ${LOG_DIR}/"
