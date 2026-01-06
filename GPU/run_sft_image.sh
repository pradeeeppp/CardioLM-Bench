#!/bin/bash
# ============================================================================
# SFT - IMAGE (NIH Chest X-ray)
# Fine-tuning Qwen2-VL on NIH Chest X-ray dataset (~110k images)
# GPU: 2x H100 (80GB each)
# Estimated time: 4-6 hours
# ============================================================================

#SBATCH --job-name=sft_image_nih
#SBATCH --output=logs/sft_image_%j.out
#SBATCH --error=logs/sft_image_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gres=gpu:H100:2
#SBATCH --time=08:00:00
#SBATCH --mail-type=BEGIN,END,FAIL

# ============================================================================
# LOAD CONFIGURATION
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# Override SBATCH defaults with config values
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --mail-user=${USER_EMAIL}

# ============================================================================
# PARSE ARGUMENTS
# ============================================================================
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-VL-2B-Instruct}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-}"  # Empty = use all samples
NUM_GPUS=2

# Help message
if [[ "$1" == "--help" ]]; then
    echo "Usage: sbatch run_sft_image.sh [OPTIONS]"
    echo ""
    echo "Fine-tune Qwen2-VL on NIH Chest X-ray dataset"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_NAME      Model to fine-tune (default: Qwen/Qwen2-VL-2B-Instruct)"
    echo "  BATCH_SIZE      Per-GPU batch size (default: 4)"
    echo "  GRAD_ACCUM      Gradient accumulation steps (default: 8)"
    echo "  NUM_EPOCHS      Number of training epochs (default: 3)"
    echo "  LEARNING_RATE   Learning rate (default: 2e-4)"
    echo "  LORA_R          LoRA rank (default: 16)"
    echo "  LORA_ALPHA      LoRA alpha (default: 32)"
    echo "  MAX_SAMPLES     Max samples to use (default: all)"
    echo ""
    echo "Example:"
    echo "  BATCH_SIZE=8 NUM_EPOCHS=5 sbatch run_sft_image.sh"
    exit 0
fi

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================
echo "============================================================"
echo "SFT - IMAGE (NIH Chest X-ray)"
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
export TRITON_CACHE_DIR="$TRITON_CACHE_DIR"

# Create output directories
OUTPUT_DIR="$RESULTS_ROOT/sft/image/run_$SLURM_JOB_ID"
CHECKPOINT_DIR="$CHECKPOINTS_ROOT/sft/image/run_$SLURM_JOB_ID"
mkdir -p "$OUTPUT_DIR" "$CHECKPOINT_DIR"

# ============================================================================
# GPU CHECK
# ============================================================================
echo ""
echo "=== GPU Configuration ==="
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi
echo ""

echo "=== PyTorch GPU Check ==="
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version: {torch.version.cuda}')
print(f'Number of GPUs: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
    props = torch.cuda.get_device_properties(i)
    print(f'    Memory: {props.total_memory / 1e9:.1f} GB')
"

# ============================================================================
# CONFIGURATION SUMMARY
# ============================================================================
echo ""
echo "=== Training Configuration ==="
echo "Model: $MODEL_NAME"
echo "Dataset: NIH Chest X-ray (~110k images)"
echo "Data path: $NIH_DATA_PATH"
echo "Output dir: $OUTPUT_DIR"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo ""
echo "Training params:"
echo "  Batch size (per GPU): $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Effective batch size: $((BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"
echo "  Epochs: $NUM_EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo "  LoRA rank: $LORA_R"
echo "  LoRA alpha: $LORA_ALPHA"
echo "  Max samples: ${MAX_SAMPLES:-all}"
echo "  Num GPUs: $NUM_GPUS"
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

# Using accelerate for multi-GPU training
accelerate launch \
    --num_processes=$NUM_GPUS \
    --mixed_precision=bf16 \
    "$PROJECT_ROOT/SFT/NIH_CXR_SFT.py" \
    --model_name "$MODEL_NAME" \
    --data_path "$NIH_DATA_PATH" \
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
echo "Checkpoints saved to: $CHECKPOINT_DIR"
echo "============================================================"

exit $TRAIN_EXIT_CODE
