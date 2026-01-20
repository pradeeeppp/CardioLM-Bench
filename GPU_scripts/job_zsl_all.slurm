#!/bin/bash
#SBATCH --job-name=zsl_all
#SBATCH --output=logs/zsl_all_%j.out
#SBATCH --error=logs/zsl_all_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=12:00:00

# =============================================================================
# SLURM JOB: ALL ZERO-SHOT EVALUATIONS
# =============================================================================

echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Start Time: $(date)"
echo "=============================================="

mkdir -p logs

module load cuda/12.1
module load anaconda3
source activate sft_env

export HF_HOME=/scratch/$USER/.cache/huggingface
export CUDA_VISIBLE_DEVICES=0

cd $SLURM_SUBMIT_DIR/../BASELINE_ZSL_QWEN

echo "Running Text ZSL..."
python text_zsl.py \
    --data /path/to/framingham.csv \
    --all-models \
    --max-samples 500 \
    --output-dir ./outputs/text_zsl_${SLURM_JOB_ID}

echo "Running Image ZSL..."
python image_zsl.py \
    --data /path/to/Data_Entry.csv \
    --image-dir /path/to/images \
    --all-models \
    --max-samples 200 \
    --output-dir ./outputs/image_zsl_${SLURM_JOB_ID}

echo "Running Video ZSL..."
python video_zsl.py \
    --data /path/to/FileList.csv \
    --video-dir /path/to/Videos \
    --all-models \
    --max-samples 200 \
    --output-dir ./outputs/video_zsl_${SLURM_JOB_ID}

echo "End Time: $(date)"
