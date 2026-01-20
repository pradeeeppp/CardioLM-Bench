#!/bin/bash
#SBATCH --job-name=image_sft
#SBATCH --output=logs/image_sft_%j.out
#SBATCH --error=logs/image_sft_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=48:00:00

# =============================================================================
# SLURM JOB: IMAGE SFT (NIH Chest X-Ray)
# =============================================================================

echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=============================================="

mkdir -p logs

module load cuda/12.1
module load anaconda3
source activate sft_env

export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export CUDA_VISIBLE_DEVICES=0

cd $SLURM_SUBMIT_DIR/../BASELINE_SFT_QWEN

python image_sft.py \
    --data /path/to/Data_Entry.csv \
    --image-dir /path/to/images \
    --model qwen2-vl-2b \
    --epochs 10 \
    --batch-size 2 \
    --output-dir ./outputs/image_sft_${SLURM_JOB_ID}

echo "End Time: $(date)"
