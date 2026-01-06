#!/bin/bash
# ============================================================================
# SFT - VIDEO (EchoNet-Dynamic)
# Fine-tuning Qwen2-VL on EchoNet echocardiogram videos (~10k videos)
# GPU: 4x H100 (80GB each) - Videos are memory intensive!
# Estimated time: 6-10 hours
# ============================================================================

#SBATCH --job-name=sft_video_echonet
#SBATCH --output=logs/sft_video_%j.out
#SBATCH --error=logs/sft_video_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --gres=gpu:H100:4
#SBATCH --time=12:00:00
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
BATCH_SIZE="${BATCH_SIZE:-2}"          # Smaller batch for video (more memory)
GRAD_ACCUM="${GRAD_ACCUM:-16}"         # Higher accumulation to compensate
NUM_EPOCHS="${NUM_EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
NUM_FRAMES="${NUM_FRAMES:-8}"          # Frames to sample per video
MAX_SAMPLES="${MAX_SAMPLES:-}"
NUM_GPUS=4

# Help message
if [[ "$1" == "--help" ]]; then
    echo "Usage: sbatch run_sft_video.sh [OPTIONS]"
    echo ""
    echo "Fine-tune Qwen2-VL on EchoNet-Dynamic video dataset"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_NAME      Model to fine-tune (default: Qwen/Qwen2-VL-2B-Instruct)"
    echo "  BATCH_SIZE      Per-GPU batch size (default: 2)"
    echo "  GRAD_ACCUM      Gradient accumulation steps (default: 16)"
    echo "  NUM_EPOCHS      Number of training epochs (default: 3)"
    echo "  LEARNING_RATE   Learning rate (default: 2e-4)"
    echo "  NUM_FRAMES      Frames per video (default: 8)"
    echo "  MAX_SAMPLES     Max samples to use (default: all)"
    echo ""
    exit 0
fi

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================
echo "============================================================"
echo "SFT - VIDEO (EchoNet-Dynamic)"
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
OUTPUT_DIR="$RESULTS_ROOT/sft/video/run_$SLURM_JOB_ID"
CHECKPOINT_DIR="$CHECKPOINTS_ROOT/sft/video/run_$SLURM_JOB_ID"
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
print(f'Number of GPUs: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)} ({props.total_memory / 1e9:.1f} GB)')
"

# ============================================================================
# CONFIGURATION SUMMARY
# ============================================================================
echo ""
echo "=== Training Configuration ==="
echo "Model: $MODEL_NAME"
echo "Dataset: EchoNet-Dynamic (~10k videos)"
echo "Data path: $ECHONET_DATA_PATH"
echo "Output dir: $OUTPUT_DIR"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo ""
echo "Training params:"
echo "  Batch size (per GPU): $BATCH_SIZE"
echo "  Gradient accumulation: $GRAD_ACCUM"
echo "  Effective batch size: $((BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"
echo "  Epochs: $NUM_EPOCHS"
echo "  Learning rate: $LEARNING_RATE"
echo "  Frames per video: $NUM_FRAMES"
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

# Using DeepSpeed for video training (more memory efficient)
deepspeed --num_gpus=$NUM_GPUS \
    "$PROJECT_ROOT/SFT/echonet_sft.py" \
    --model_name "$MODEL_NAME" \
    --data_path "$ECHONET_DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --num_frames $NUM_FRAMES \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --deepspeed_config "$PROJECT_ROOT/configs/ds_config_video.json" \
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
