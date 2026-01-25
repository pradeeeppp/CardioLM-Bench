#!/bin/bash
#SBATCH --job-name=text_zsl
#SBATCH --output=logs/text_zsl_%j.out
#SBATCH --error=logs/text_zsl_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=12:00:00

# =============================================================================
# SLURM JOB: TEXT ZSL (Framingham CHD Zero-Shot)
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
python text_zsl.py \
    --data /path/to/framingham.csv \
    --model qwen2.5-3b \
    --max-samples 500 \
    --output-dir ./outputs/text_zsl_${SLURM_JOB_ID}

echo "=============================================="
echo "End Time: $(date)"
echo "=============================================="
