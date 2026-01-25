#!/bin/bash
# HPC Environment Setup Script
# Run this in an interactive SLURM job: srun --partition=gpu_h100_4 --gres=gpu:1 --time=01:00:00 --mem=64G --pty bash

set -e  # Exit on error

echo "=========================================="
echo "HPC Environment Setup"
echo "=========================================="
echo ""

# Step 1: Load modules
echo "Step 1: Loading modules..."
module load cuda/12.1
module load python/3.10 2>/dev/null || module load python/3.11 2>/dev/null || echo "Python module not found, using system Python"
module load anaconda3 2>/dev/null || echo "Anaconda3 module not found, continuing..."

# Verify Python
echo "Python version: $(python --version)"
echo ""

# Step 2: Create virtual environment
echo "Step 2: Creating virtual environment..."
if [ -d "venv_cardio" ]; then
    echo "Virtual environment already exists. Skipping creation."
else
    python -m venv venv_cardio
    echo "Virtual environment created."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv_cardio/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel
echo ""

# Step 3: Install PyTorch with CUDA
echo "Step 3: Installing PyTorch with CUDA support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
echo ""

# Step 4: Install core dependencies
echo "Step 4: Installing core dependencies..."
pip install transformers>=4.40.0 accelerate>=0.28.0 peft>=0.10.0 bitsandbytes>=0.43.0
pip install safetensors>=0.4.0 qwen-vl-utils>=0.0.2
pip install sentencepiece>=0.1.99 tiktoken>=0.5.0
pip install pandas>=2.0.0 numpy>=1.24.0 scipy>=1.11.0 scikit-learn>=1.3.0
pip install pillow>=10.0.0 opencv-python>=4.8.0
pip install tqdm>=4.65.0 pyyaml>=6.0
pip install kaggle>=1.5.0 huggingface-hub>=0.21.0
echo ""

# Step 5: Verify installation
echo "Step 5: Verifying installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
if python -c "import torch; torch.cuda.is_available()" 2>/dev/null; then
    python -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0)}')"
fi
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
python -c "import peft; print(f'PEFT version: {peft.__version__}')"
echo ""

# Step 6: Check Kaggle setup
echo "Step 6: Checking Kaggle API setup..."
if [ -f ~/.kaggle/kaggle.json ]; then
    echo "✓ Kaggle API credentials found"
    kaggle datasets list > /dev/null 2>&1 && echo "✓ Kaggle API working" || echo "⚠ Kaggle API test failed (may need to set up credentials)"
else
    echo "⚠ Kaggle credentials not found at ~/.kaggle/kaggle.json"
    echo "  To set up:"
    echo "  1. Download kaggle.json from https://www.kaggle.com/settings"
    echo "  2. Upload it: scp kaggle.json hrishikesh@hpc01:~/.kaggle/"
    echo "  3. Set permissions: chmod 600 ~/.kaggle/kaggle.json"
fi
echo ""

echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the environment in future sessions:"
echo "  source venv_cardio/bin/activate"
echo ""
echo "To test scripts, run:"
echo "  bash quick_test_hpc.sh"
echo ""
