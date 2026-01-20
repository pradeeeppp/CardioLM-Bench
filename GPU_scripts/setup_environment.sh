#!/bin/bash
# =============================================================================
# ENVIRONMENT SETUP SCRIPT FOR HPC
# =============================================================================
# Usage: bash setup_environment.sh
# =============================================================================

set -e  # Exit on error

echo "=============================================="
echo "Setting up SFT/ZSL Environment"
echo "=============================================="

# Load modules (adjust for your HPC)
module load cuda/12.1 2>/dev/null || echo "CUDA module not found, skipping..."
module load anaconda3 2>/dev/null || module load miniconda 2>/dev/null || echo "Conda module not found..."

# Create conda environment
echo "Creating conda environment..."
if conda env list | grep -q "sft_env"; then
    echo "Environment 'sft_env' already exists. Updating..."
    conda env update -f environment.yml
else
    conda env create -f environment.yml
fi

# Activate environment
echo "Activating environment..."
source activate sft_env || conda activate sft_env

# Verify installation
echo ""
echo "=============================================="
echo "Verifying Installation"
echo "=============================================="

python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA Version: {torch.version.cuda}')" 2>/dev/null || echo "CUDA version check failed"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"
python -c "import bitsandbytes; print(f'BitsAndBytes: {bitsandbytes.__version__}')"

echo ""
echo "=============================================="
echo "Environment setup complete!"
echo "Activate with: conda activate sft_env"
echo "=============================================="
