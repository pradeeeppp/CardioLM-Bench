#!/bin/bash
#SBATCH --job-name=video_sft
#SBATCH --output=logs/video_sft_%j.out
#SBATCH --error=logs/video_sft_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=48:00:00

# =============================================================================
# SLURM JOB: VIDEO SFT (EchoNet EF Prediction)
# =============================================================================
# This script automatically downloads the dataset if not present
# Outputs are organized in: datasets/, checkpoints/, results/, logs/
# =============================================================================

echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=============================================="

mkdir -p logs

# Load modules
module load cuda/12.1
module load anaconda3

# Activate environment
source activate sft_env

# Set environment variables
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0

# Navigate to project directory
cd $SLURM_SUBMIT_DIR/../BASELINE_SFT_QWEN

# Run training (dataset will be auto-downloaded if not present)
python video_sft.py \
    --model qwen2-vl-2b \
    --mode vision \
    --epochs 10 \
    --batch-size 2 \
    --output-dir ./outputs/video_sft_${SLURM_JOB_ID}

echo "=============================================="
echo "End Time: $(date)"
echo "=============================================="
