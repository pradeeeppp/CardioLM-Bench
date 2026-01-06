#!/bin/bash
# ============================================================================
# SFT - TEXT (Framingham Heart Study)
# Fine-tuning Qwen2-VL on Framingham tabular/text data (~4k samples)
# GPU: 1x H100 (80GB) - Text is lightweight
# Estimated time: 1-2 hours
# ============================================================================

#SBATCH --job-name=sft_text_framingham
#SBATCH --output=logs/sft_text_%j.out
#SBATCH --error=logs/sft_text_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:H100:1
#SBATCH --time=04:00:00
#SBATCH --mail-type=BEGIN,END,FAIL

# ============================================================================
# LOAD CONFIGURATION
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# ============================================================================
# PARSE ARGUMENTS
# ============================================================================
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-VL-2B-Instruct}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-5}"          # More epochs for smaller dataset
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
NUM_GPUS=1

# Help message
if [[ "$1" == "--help" ]]; then
    echo "Usage: sbatch run_sft_text.sh [OPTIONS]"
    echo ""
    echo "Fine-tune Qwen2-VL on Framingham text dataset"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_NAME      Model to fine-tune (default: Qwen/Qwen2-VL-2B-Instruct)"
    echo "  BATCH_SIZE      Batch size (default: 8)"
    echo "  GRAD_ACCUM      Gradient accumulation steps (default: 4)"
    echo "  NUM_EPOCHS      Number of training epochs (default: 5)"
    echo "  LEARNING_RATE   Learning rate (default: 2e-4)"
    echo "  MAX_SAMPLES     Max samples to use (default: all)"
    echo ""
    exit 0
fi

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================
echo "============================================================"
echo "SFT - TEXT (Framingham Heart Study)"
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

# Create output directories
OUTPUT_DIR="$RESULTS_ROOT/sft/text/run_$SLURM_JOB_ID"
CHECKPOINT_DIR="$CHECKPOINTS_ROOT/sft/text/run_$SLURM_JOB_ID"
mkdir -p "$OUTPUT_DIR" "$CHECKPOINT_DIR"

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
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

# ============================================================================
# CONFIGURATION SUMMARY
# ============================================================================
echo ""
echo "=== Training Configuration ==="
echo "Model: $MODEL_NAME"
echo "Dataset: Framingham Heart Study (~4k samples)"
echo "Data path: $FRAMINGHAM_DATA_PATH"
echo "Output dir: $OUTPUT_DIR"
echo ""
echo "Training params:"
echo "  Batch size: $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Effective batch size: $((BATCH_SIZE * GRAD_ACCUM))"
echo "  Epochs: $NUM_EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo "  LoRA rank: $LORA_R"
echo "  Max samples: ${MAX_SAMPLES:-all}"
echo "============================================================"

# ============================================================================
# GPU MONITORING (background)
# ============================================================================
nvidia-smi dmon -s mu -d 10 > "$OUTPUT_DIR/gpu_monitor.log" 2>&1 &
MONITOR_PID=$!

# ============================================================================
# RUN TRAINING
# ============================================================================
echo ""
echo "=== Starting Training ==="
echo ""

python3 "$PROJECT_ROOT/SFT/framingham_sft.py" \
    --model_name "$MODEL_NAME" \
    --data_path "$FRAMINGHAM_DATA_PATH/framingham_RAW Dataset.csv" \
    --output_dir "$OUTPUT_DIR" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    ${MAX_SAMPLES:+--max_samples $MAX_SAMPLES}

TRAIN_EXIT_CODE=$?

# ============================================================================
# CLEANUP
# ============================================================================
kill $MONITOR_PID 2>/dev/null || true

echo ""
echo "============================================================"
echo "Training completed with exit code: $TRAIN_EXIT_CODE"
echo "End time: $(date)"
echo "Results saved to: $OUTPUT_DIR"
echo "============================================================"

exit $TRAIN_EXIT_CODE
