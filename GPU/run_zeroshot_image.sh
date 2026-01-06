#!/bin/bash
# ============================================================================
# ZERO-SHOT - IMAGE (NIH Chest X-ray VQA)
# Zero-shot inference on NIH Chest X-ray using Qwen2-VL/Qwen2.5-VL
# GPU: 1x H100 (80GB) - Inference only
# Estimated time: 2-4 hours for full dataset
# ============================================================================

#SBATCH --job-name=zs_image_nih
#SBATCH --output=logs/zs_image_%j.out
#SBATCH --error=logs/zs_image_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=06:00:00
#SBATCH --mail-type=BEGIN,END,FAIL

# ============================================================================
# LOAD CONFIGURATION
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# ============================================================================
# PARSE ARGUMENTS
# ============================================================================
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-VL-3B-Instruct}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_SAMPLES="${NUM_SAMPLES:-}"          # Empty = all samples
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
TEMPERATURE="${TEMPERATURE:-0.1}"
USE_4BIT="${USE_4BIT:-true}"            # Memory optimization

# Help message
if [[ "$1" == "--help" ]]; then
    echo "Usage: sbatch run_zeroshot_image.sh [OPTIONS]"
    echo ""
    echo "Zero-shot VQA inference on NIH Chest X-ray dataset"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_NAME      Model to use (default: Qwen/Qwen2.5-VL-3B-Instruct)"
    echo "  BATCH_SIZE      Batch size (default: 4)"
    echo "  NUM_SAMPLES     Number of samples (default: all)"
    echo "  MAX_NEW_TOKENS  Max tokens to generate (default: 128)"
    echo "  TEMPERATURE     Sampling temperature (default: 0.1)"
    echo "  USE_4BIT        Use 4-bit quantization (default: true)"
    echo ""
    exit 0
fi

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================
echo "============================================================"
echo "ZERO-SHOT - IMAGE (NIH Chest X-ray VQA)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "============================================================"

# Load modules
module load anaconda/3 2>/dev/null || module load conda 2>/dev/null || true

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate "$CONDA_ENV_NAME"

# Set paths
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
export HF_HOME="$HF_HOME"
export HF_TOKEN="$HF_TOKEN"
export TORCH_HOME="$TORCH_HOME"

# Create output directory
OUTPUT_DIR="$RESULTS_ROOT/zero_shot/image/run_$SLURM_JOB_ID"
mkdir -p "$OUTPUT_DIR"

# ============================================================================
# GPU CHECK
# ============================================================================
echo ""
echo "=== GPU Configuration ==="
nvidia-smi
echo ""

echo "=== PyTorch GPU Check ==="
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    props = torch.cuda.get_device_properties(0)
    print(f'Memory: {props.total_memory / 1e9:.1f} GB')
    print(f'BF16 Support: {torch.cuda.is_bf16_supported()}')
"

# ============================================================================
# CONFIGURATION SUMMARY
# ============================================================================
echo ""
echo "=== Inference Configuration ==="
echo "Model: $MODEL_NAME"
echo "Dataset: NIH Chest X-ray (~110k images)"
echo "Data path: $NIH_DATA_PATH"
echo "Output dir: $OUTPUT_DIR"
echo ""
echo "Inference params:"
echo "  Batch size: $BATCH_SIZE"
echo "  Num samples: ${NUM_SAMPLES:-all}"
echo "  Max new tokens: $MAX_NEW_TOKENS"
echo "  Temperature: $TEMPERATURE"
echo "  4-bit quantization: $USE_4BIT"
echo "============================================================"

# ============================================================================
# GPU MONITORING (background)
# ============================================================================
nvidia-smi dmon -s mu -d 10 > "$OUTPUT_DIR/gpu_monitor.log" 2>&1 &
MONITOR_PID=$!

# ============================================================================
# RUN INFERENCE
# ============================================================================
echo ""
echo "=== Starting Zero-Shot Inference ==="
echo ""

# Construct 4-bit flag
USE_4BIT_FLAG=""
if [[ "$USE_4BIT" == "true" ]]; then
    USE_4BIT_FLAG="--use_4bit"
fi

python3 "$PROJECT_ROOT/zero_shot/nih_chest_xray_qwen_vqa.py" \
    --model_name "$MODEL_NAME" \
    --images_dir "$NIH_DATA_PATH" \
    --labels_csv "$NIH_DATA_PATH/Data_Entry_2017.csv" \
    --output_dir "$OUTPUT_DIR" \
    --batch_size $BATCH_SIZE \
    --max_new_tokens $MAX_NEW_TOKENS \
    --temperature $TEMPERATURE \
    ${NUM_SAMPLES:+--num_samples $NUM_SAMPLES} \
    $USE_4BIT_FLAG

INFER_EXIT_CODE=$?

# ============================================================================
# CLEANUP
# ============================================================================
kill $MONITOR_PID 2>/dev/null || true

echo ""
echo "============================================================"
echo "Inference completed with exit code: $INFER_EXIT_CODE"
echo "End time: $(date)"
echo "Results saved to: $OUTPUT_DIR"
echo "============================================================"

exit $INFER_EXIT_CODE
