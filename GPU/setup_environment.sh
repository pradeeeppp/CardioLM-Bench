#!/bin/bash
# ============================================================================
# ENVIRONMENT SETUP SCRIPT
# Run this ONCE before running any experiments
# Usage: bash setup_environment.sh
# ============================================================================

set -e  # Exit on error

echo "============================================================"
echo "CARDIO PROJECT - ENVIRONMENT SETUP"
echo "============================================================"

# Load configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

# ============================================================================
# 1. CREATE CONDA ENVIRONMENT
# ============================================================================
echo ""
echo "[1/4] Setting up Conda environment: $CONDA_ENV_NAME"
echo "------------------------------------------------------------"

module load anaconda/3 2>/dev/null || module load conda 2>/dev/null || true

# Initialize conda
source $(conda info --base)/etc/profile.d/conda.sh

# Check if environment exists
if conda env list | grep -q "^$CONDA_ENV_NAME "; then
    echo "Environment '$CONDA_ENV_NAME' already exists. Updating..."
    conda activate "$CONDA_ENV_NAME"
else
    echo "Creating new environment '$CONDA_ENV_NAME'..."
    conda create -n "$CONDA_ENV_NAME" python=3.11 -y
    conda activate "$CONDA_ENV_NAME"
fi

# ============================================================================
# 2. INSTALL PYTORCH WITH CUDA
# ============================================================================
echo ""
echo "[2/4] Installing PyTorch with CUDA support"
echo "------------------------------------------------------------"

pip install --upgrade pip

# PyTorch with CUDA 12.1 (compatible with H100)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# ============================================================================
# 3. INSTALL DEPENDENCIES
# ============================================================================
echo ""
echo "[3/4] Installing project dependencies"
echo "------------------------------------------------------------"

# Core ML libraries
pip install transformers>=4.45.0
pip install accelerate>=0.30.0
pip install peft>=0.10.0
pip install bitsandbytes>=0.43.0
pip install datasets>=2.18.0

# Qwen-VL specific
pip install qwen-vl-utils

# Data processing
pip install pandas numpy scikit-learn
pip install pillow opencv-python-headless
pip install av  # For video processing

# Visualization
pip install matplotlib seaborn

# Utilities
pip install tqdm scipy
pip install huggingface_hub

# DeepSpeed for distributed training
pip install deepspeed

# Kaggle for data download
pip install kaggle

# ============================================================================
# 4. CREATE DIRECTORY STRUCTURE
# ============================================================================
echo ""
echo "[4/4] Creating project directory structure"
echo "------------------------------------------------------------"

# Main directories
mkdir -p "$PROJECT_ROOT"/{data,results,logs,checkpoints}
mkdir -p "$PROJECT_ROOT"/.cache/{huggingface,torch,triton}

# Data subdirectories
mkdir -p "$DATA_ROOT"/{nih-chest-xrays,EchoNet-Dynamic,framingham}

# Results subdirectories
mkdir -p "$RESULTS_ROOT"/{sft,zero_shot}/{image,video,text}

# Logs subdirectories  
mkdir -p "$LOGS_ROOT"/{sft,zero_shot}/{image,video,text}

# Checkpoints subdirectories
mkdir -p "$CHECKPOINTS_ROOT"/{sft,zero_shot}/{image,video,text}

# Scripts directory
mkdir -p "$PROJECT_ROOT"/scripts

echo ""
echo "============================================================"
echo "SETUP COMPLETE!"
echo "============================================================"
echo ""
echo "Directory structure created:"
echo "  $PROJECT_ROOT/"
echo "  ├── data/"
echo "  │   ├── nih-chest-xrays/     (NIH Chest X-ray dataset)"
echo "  │   ├── EchoNet-Dynamic/     (EchoNet video dataset)"
echo "  │   └── framingham/          (Framingham text dataset)"
echo "  ├── results/"
echo "  │   ├── sft/{image,video,text}/"
echo "  │   └── zero_shot/{image,video,text}/"
echo "  ├── logs/"
echo "  ├── checkpoints/"
echo "  └── scripts/"
echo ""
echo "Next steps:"
echo "  1. Update config.sh with your SLURM account and email"
echo "  2. Download datasets to $DATA_ROOT"
echo "  3. Copy your .py scripts to $PROJECT_ROOT"
echo "  4. Run experiments with: sbatch run_*.sh"
echo ""
