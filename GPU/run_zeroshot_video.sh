#!/bin/bash
# ============================================================================
# ZERO-SHOT - VIDEO (EchoNet-Dynamic EF Prediction)
# Zero-shot ejection fraction prediction from echocardiogram videos
# GPU: 2x H100 (80GB each) - Video frames are memory intensive
# Estimated time: 3-5 hours
# ============================================================================

#SBATCH --job-name=zs_video_echonet
#SBATCH --output=logs/zs_video_%j.out
#SBATCH --error=logs/zs_video_%j.err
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

# ============================================================================
# PARSE ARGUMENTS
# ============================================================================
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-VL-2B-Instruct}"
NUM_SAMPLES="${NUM_SAMPLES:-}"          # Empty = all samples
NUM_FRAMES="${NUM_FRAMES:-4}"           # Frames per video
FRAME_STRATEGY="${FRAME_STRATEGY:-ed_es}"  # ed_es, middle, or multi
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-50}"
USE_4BIT="${USE_4BIT:-true}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"

# Help message
if [[ "$1" == "--help" ]]; then
    echo "Usage: sbatch run_zeroshot_video.sh [OPTIONS]"
    echo ""
    echo "Zero-shot EF prediction on EchoNet-Dynamic videos"
    echo ""
    echo "Environment variables:"
    echo "  MODEL_NAME      Model to use (default: Qwen/Qwen2-VL-2B-Instruct)"
    echo "  NUM_SAMPLES     Number of samples (default: all)"
    echo "  NUM_FRAMES      Frames per video (default: 4)"
    echo "  FRAME_STRATEGY  Frame selection: ed_es, middle, multi (default: ed_es)"
    echo "  IMAGE_SIZE      Frame resize size (default: 224)"
    echo "  USE_4BIT        Use 4-bit quantization (default: true)"
    echo ""
    exit 0
fi

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================
echo "============================================================"
echo "ZERO-SHOT - VIDEO (EchoNet-Dynamic EF Prediction)"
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
OUTPUT_DIR="$RESULTS_ROOT/zero_shot/video/run_$SLURM_JOB_ID"
mkdir -p "$OUTPUT_DIR"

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
print(f'PyTorch: {torch.__version__}')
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
echo "=== Inference Configuration ==="
echo "Model: $MODEL_NAME"
echo "Dataset: EchoNet-Dynamic (~10k videos)"
echo "Data path: $ECHONET_DATA_PATH"
echo "Output dir: $OUTPUT_DIR"
echo ""
echo "Inference params:"
echo "  Num samples: ${NUM_SAMPLES:-all}"
echo "  Frames per video: $NUM_FRAMES"
echo "  Frame strategy: $FRAME_STRATEGY"
echo "  Image size: $IMAGE_SIZE"
echo "  Max new tokens: $MAX_NEW_TOKENS"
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

# Construct flags
USE_4BIT_FLAG=""
if [[ "$USE_4BIT" == "true" ]]; then
    USE_4BIT_FLAG="--use_4bit"
fi

python3 "$PROJECT_ROOT/zero_shot/echonet_zeroshot_ef.py" \
    --model_name "$MODEL_NAME" \
    --dataset_path "$ECHONET_DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --num_frames $NUM_FRAMES \
    --frame_strategy "$FRAME_STRATEGY" \
    --image_size $IMAGE_SIZE \
    --max_new_tokens $MAX_NEW_TOKENS \
    ${NUM_SAMPLES:+--num_samples $NUM_SAMPLES} \
    $USE_4BIT_FLAG \
    --save_predictions \
    --save_visualizations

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
