# GPU Scripts - HPC Deployment Guide

## Quick Start

```bash
# 1. Setup environment (first time only)
bash setup_environment.sh

# 2. Run pre-submission tests
python test_before_submit.py --quick

# 3. Test GPU
python test_gpu_quick.py

# 4. Test data loading
python test_data_loading.py --framingham /path/to/data.csv

# 5. Submit jobs
bash run_all_jobs.sh
```

## File Structure

```
GPU_scripts/
├── environment.yml          # Conda environment (run this to install all packages)
├── requirements.txt          # Pip requirements
├── setup_environment.sh      # Environment setup script
│
├── job_text_sft.slurm       # SLURM job for text SFT
├── job_image_sft.slurm      # SLURM job for image SFT
├── job_video_sft.slurm      # SLURM job for video SFT
├── job_zsl_all.slurm        # SLURM job for all ZSL
├── run_all_jobs.sh          # Submit all jobs at once
│
├── test_before_submit.py    # Pre-submission validation (110% guarantee)
├── test_gpu_quick.py        # Quick GPU test
├── test_data_loading.py     # Data path validation
└── README.md                # This file
```

## Pre-Submission Checklist

- [ ] Run `python test_before_submit.py --quick` - ALL tests pass
- [ ] Run `python test_gpu_quick.py` - GPU working
- [ ] Run `python test_data_loading.py` - Data paths correct
- [ ] Update data paths in SLURM scripts
- [ ] Update output directories in SLURM scripts

## Environment Setup

### Option 1: Conda (Recommended)
```bash
conda env create -f environment.yml
conda activate sft_env
```

### Option 2: Pip
```bash
# Install PyTorch first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
pip install -r requirements.txt
```

## SLURM Job Scripts

Edit the following in each `.slurm` file before submission:
1. `--partition` - Your HPC partition name
2. `--time` - Job time limit
3. `--gres=gpu:1` - GPU request (change for multi-GPU)
4. Data paths in the python command

## Testing Scripts

### test_before_submit.py
Validates everything works before HPC submission:
- All imports
- GPU/CUDA availability
- Script syntax
- Core functions

```bash
python test_before_submit.py --quick   # Fast (no model loading)
python test_before_submit.py --full    # Complete (loads model)
```

### test_gpu_quick.py
Quick GPU validation:
- CUDA availability
- GPU memory
- Tensor operations

### test_data_loading.py
Validates data paths and formats:
```bash
python test_data_loading.py \
    --framingham /path/to/framingham.csv \
    --nih /path/to/Data_Entry.csv --nih-images /path/to/images \
    --echonet /path/to/FileList.csv --echonet-videos /path/to/Videos
```

## Troubleshooting

### CUDA out of memory
- Reduce `--batch-size`
- Increase `--gradient-accumulation-steps`

### Module not found
- Ensure environment is activated: `conda activate sft_env`
- Re-run `pip install -r requirements.txt`

### Job timeout
- Increase `--time` in SLURM script
- Reduce `--epochs` or `--max-samples`
