#!/bin/bash
# Run evaluation on Ambrosia, AbgCoQA, and AmbiQT datasets with their specific metrics
# Usage: ./bin/experiments/eval_datasets.sh MODEL_PATH [DATASET] [SPLIT] [NUM_GPUS]
#
# Examples:
#   ./bin/experiments/eval_datasets.sh /path/to/model                           # All datasets, all splits
#   ./bin/experiments/eval_datasets.sh /path/to/model abgcoqa                   # AbgCoQA only (ambig + unambig)
#   ./bin/experiments/eval_datasets.sh /path/to/model ambrosia ambig            # Ambrosia ambig only
#   ./bin/experiments/eval_datasets.sh /path/to/model ambiqt                    # AmbiQT (ambig only)
#   ./bin/experiments/eval_datasets.sh /path/to/model abgcoqa ambig 4           # AbgCoQA ambig, 4 GPUs
#
# Available datasets: abgcoqa, ambrosia, ambiqt, all
# Available splits: ambig, unambig, both, all

set -e

# Parse arguments
MODEL_PATH=${1:-"Qwen/Qwen3-4B-Instruct-2507"}
DATASET=${2:-"all"}
SPLIT=${3:-"all"}
NUM_GPUS=${4:-4}

# Source environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Setup logging
LOG_DIR="${HOME}/intentrl_logs/eval_datasets"
mkdir -p "${LOG_DIR}"

# Extract model name for output naming
MODEL_NAME=$(basename "${MODEL_PATH}" | tr '/' '_')

echo "=== Dataset Evaluation ==="
echo "Model: ${MODEL_PATH}"
echo "Dataset: ${DATASET}"
echo "Split: ${SPLIT}"
echo "GPUs: ${NUM_GPUS}"
echo ""

# Build GPU list
GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))

# Judge model settings
JUDGE_MODEL="Qwen/Qwen3-4B-Instruct-2507"
JUDGE_MAX_TOKENS=32
JUDGE_TEMPERATURE=0.0
JUDGE_TOP_P=1.0

# Function to run AbgCoQA evaluation
run_abgcoqa() {
    local split=$1  # ambig or unambig
    local dataset_name="abgcoqa_${split}"
    local output_name="${MODEL_NAME}_abgcoqa_${split}"
    local log_file="${LOG_DIR}/${output_name}_$(date +%Y%m%d_%H%M%S).log"
    
    echo "Running AbgCoQA evaluation (${split})..."
    echo "Output: /data/test_results/abgcoqa/${output_name}"
    echo "Log: ${log_file}"
    echo ""
    
    CUDA_VISIBLE_DEVICES=${GPU_LIST} python src/intentrl/benchmark/run_inference_and_metrics.py \
        --config-name "abgcoqa_grpo" \
        mode=inference \
        dataset="${dataset_name}" \
        user_prompt=abgcoqa_ambig \
        mode.pretrained_model_name_or_path="${MODEL_PATH}" \
        mode.output_dir="/data/test_results/abgcoqa/" \
        mode.output_name="${output_name}" \
        mode.max_tokens=2500 \
        'mode.metrics.metrics=["abgcoqa", "abgcoqa_judge"]' \
        judge_prompt=llm_as_a_judge \
        mode.judge_model="${JUDGE_MODEL}" \
        mode.judge_max_tokens=${JUDGE_MAX_TOKENS} \
        mode.judge_temperature=${JUDGE_TEMPERATURE} \
        mode.judge_top_p=${JUDGE_TOP_P} \
        hardware.gpu.tensor_parallel_size=${NUM_GPUS} \
        2>&1 | tee "${log_file}"
    
    echo "Completed AbgCoQA ${split}"
    echo "----------------------------------------"
}

# Function to run Ambrosia evaluation (defaults to Qwen3 config)
run_ambrosia() {
    local split=$1  # ambig or unambig
    local dataset_name="ambrosia_${split}"
    local output_name="${MODEL_NAME}_ambrosia_${split}"
    local log_file="${LOG_DIR}/${output_name}_$(date +%Y%m%d_%H%M%S).log"
    
    echo "Running Ambrosia evaluation (${split})..."
    echo "Output: /data/test_results/ambrosia/${output_name}"
    echo "Log: ${log_file}"
    echo ""
    
    CUDA_VISIBLE_DEVICES=${GPU_LIST} python src/intentrl/benchmark/run_inference_and_metrics.py \
        --config-name "ambrosia_grpo_colocate" \
        mode=inference \
        dataset="${dataset_name}" \
        user_prompt=ambrosia_ambig \
        mode.pretrained_model_name_or_path="${MODEL_PATH}" \
        mode.output_dir="/data/test_results/ambrosia/" \
        mode.output_name="${output_name}" \
        mode.max_tokens=2500 \
        'mode.metrics.metrics=["ambrosia_ambig"]' \
        hardware.gpu.tensor_parallel_size=${NUM_GPUS} \
        2>&1 | tee "${log_file}"
    
    echo "Completed Ambrosia ${split}"
    echo "----------------------------------------"
}

# Function to run AmbiQT evaluation (ambiguous-only, same metrics as Ambrosia)
run_ambiqt() {
    local output_name="${MODEL_NAME}_ambiqt_ambig"
    local log_file="${LOG_DIR}/${output_name}_$(date +%Y%m%d_%H%M%S).log"
    
    echo "Running AmbiQT evaluation (ambig)..."
    echo "Output: /data/test_results/ambiqt/${output_name}"
    echo "Log: ${log_file}"
    echo ""
    
    CUDA_VISIBLE_DEVICES=${GPU_LIST} python src/intentrl/benchmark/run_inference_and_metrics.py \
        --config-name "ambrosia_grpo_colocate" \
        mode=inference \
        dataset="ambiqt_ambig" \
        user_prompt=ambrosia_ambig \
        mode.pretrained_model_name_or_path="${MODEL_PATH}" \
        mode.output_dir="/data/test_results/ambiqt/" \
        mode.output_name="${output_name}" \
        mode.max_tokens=2500 \
        'mode.metrics.metrics=["ambrosia_ambig"]' \
        hardware.gpu.tensor_parallel_size=${NUM_GPUS} \
        2>&1 | tee "${log_file}"
    
    echo "Completed AmbiQT ambig"
    echo "----------------------------------------"
}

# Run based on dataset and split selection
run_dataset_splits() {
    local dataset=$1
    local split=$2
    
    case ${dataset} in
        abgcoqa)
            case ${split} in
                ambig)
                    run_abgcoqa "ambig"
                    ;;
                unambig)
                    run_abgcoqa "unambig"
                    ;;
                both|all)
                    run_abgcoqa "ambig"
                    run_abgcoqa "unambig"
                    ;;
                *)
                    echo "Error: Unknown split '${split}'. Use 'ambig', 'unambig', 'both', or 'all'."
                    exit 1
                    ;;
            esac
            ;;
        ambrosia)
            case ${split} in
                ambig)
                    run_ambrosia "ambig"
                    ;;
                unambig)
                    run_ambrosia "unambig"
                    ;;
                both|all)
                    run_ambrosia "ambig"
                    run_ambrosia "unambig"
                    ;;
                *)
                    echo "Error: Unknown split '${split}'. Use 'ambig', 'unambig', 'both', or 'all'."
                    exit 1
                    ;;
            esac
            ;;
        ambiqt)
            case ${split} in
                ambig|both|all)
                    # AmbiQT is ambiguous-only
                    run_ambiqt
                    ;;
                unambig)
                    echo "Error: AmbiQT has no 'unambig' split. Use 'ambig' or 'all'."
                    exit 1
                    ;;
                *)
                    echo "Error: Unknown split '${split}'. Use 'ambig', 'both', or 'all' for ambiqt."
                    exit 1
                    ;;
            esac
            ;;
        *)
            echo "Error: Unknown dataset '${dataset}'."
            echo "Available: abgcoqa, ambrosia, ambiqt, all"
            exit 1
            ;;
    esac
}

# Main execution
case ${DATASET} in
    abgcoqa)
        run_dataset_splits "abgcoqa" "${SPLIT}"
        ;;
    ambrosia)
        run_dataset_splits "ambrosia" "${SPLIT}"
        ;;
    ambiqt)
        run_dataset_splits "ambiqt" "${SPLIT}"
        ;;
    all)
        echo "Running all dataset evaluations..."
        echo "========================================="
        run_dataset_splits "abgcoqa" "${SPLIT}"
        run_dataset_splits "ambrosia" "${SPLIT}"
        ;;
    *)
        echo "Error: Unknown dataset '${DATASET}'."
        echo "Available: abgcoqa, ambrosia, all"
        exit 1
        ;;
esac

echo ""
echo "=== Evaluation Complete ==="
echo "Results saved to /data/test_results/"
echo "Logs saved to ${LOG_DIR}/"
