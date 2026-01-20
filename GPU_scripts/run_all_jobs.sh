#!/bin/bash
# =============================================================================
# SUBMIT ALL JOBS TO SLURM
# =============================================================================
# Usage: bash run_all_jobs.sh
# =============================================================================

echo "Submitting all jobs to SLURM..."

# Create logs directory
mkdir -p logs

# Submit SFT jobs
echo "Submitting Text SFT job..."
sbatch job_text_sft.slurm

echo "Submitting Image SFT job..."
sbatch job_image_sft.slurm

echo "Submitting Video SFT job..."
sbatch job_video_sft.slurm

# Submit ZSL job
echo "Submitting ZSL job..."
sbatch job_zsl_all.slurm

echo ""
echo "All jobs submitted! Check status with: squeue -u $USER"
