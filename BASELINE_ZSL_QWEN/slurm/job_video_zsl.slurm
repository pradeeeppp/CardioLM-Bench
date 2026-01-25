#!/bin/bash
#SBATCH --job-name=video_zsl
#SBATCH --output=logs/video_zsl_%j.out
#SBATCH --error=logs/video_zsl_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=12:00:00

# =============================================================================
# SLURM JOB: VIDEO ZSL (EchoNet EF Zero-Shot)
# =============================================================================
# Outputs are organized in: datasets/, results/, logs/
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
source activate zsl_env

# Set environment variables
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0

# Navigate to project directory
cd $SLURM_SUBMIT_DIR/../BASELINE_ZSL_QWEN

# Run zero-shot evaluation
python video_zsl.py \
    --data /path/to/FileList.csv \
    --video-dir /path/to/Videos \
    --model qwen2-vl-2b \
    --mode vision \
    --max-samples 200 \
    --output-dir ./outputs/video_zsl_${SLURM_JOB_ID}

echo "=============================================="
echo "End Time: $(date)"
echo "=============================================="
