#!/bin/bash
#SBATCH --job-name=text_sft
#SBATCH --output=logs/text_sft_%j.out
#SBATCH --error=logs/text_sft_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=24:00:00

# =============================================================================
# SLURM JOB: TEXT SFT (Framingham CHD Prediction)
# =============================================================================
# This script automatically downloads the dataset if not present
# Outputs are organized in: datasets/, checkpoints/, results/, logs/
# =============================================================================

echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=============================================="

# Create logs directory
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
python text_sft.py \
    --model qwen2.5-3b \
    --epochs 10 \
    --batch-size 4 \
    --output-dir ./outputs/text_sft_${SLURM_JOB_ID}

echo "=============================================="
echo "End Time: $(date)"
echo "=============================================="
