# HPC Setup and Testing Guide - Step by Step

This guide will help you set up your environment and test all scripts on the HPC cluster.

## Prerequisites
- SSH access to HPC cluster (hrishikesh@hpc01)
- Access to GPU partition (gpu_h100_4)

---

## Step 1: Connect to HPC

```bash
# From your local machine
ssh hrishikesh@hpc01
```

---

## Step 2: Navigate to Your Workspace

```bash
# Navigate to your project directory (adjust path as needed)
cd ~/cardio  # or wherever you cloned the repo
# OR if you need to clone it first:
# git clone https://github.com/madhurimavardhan99/cardio.git
# cd cardio
```

---

## Step 3: Request Interactive GPU Node for Setup

Since package installation requires compilation, use an interactive SLURM job:

```bash
# Request interactive GPU node (1 hour should be enough for setup)
srun --partition=gpu_h100_4 --gres=gpu:1 --time=01:00:00 --mem=64G --pty bash
```

Wait for the job to start (you'll see a new prompt when it's ready).

---

## Step 4: Load Required Modules

```bash
# Load CUDA and Python modules (adjust versions as needed)
module load cuda/12.1
module load python/3.10  # or python/3.11 if available
module load anaconda3    # if available

# Verify Python version
python --version
```

---

## Step 5: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv_cardio

# Activate virtual environment
source venv_cardio/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

---

## Step 6: Install Dependencies

### Option A: Install from Requirements Files (Recommended)

```bash
# Navigate to SFT directory
cd BASELINE_SFT_QWEN

# Install dependencies for image SFT (includes all common packages)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers>=4.40.0 accelerate>=0.28.0 peft>=0.10.0 bitsandbytes>=0.43.0
pip install safetensors>=0.4.0 qwen-vl-utils>=0.0.2
pip install sentencepiece>=0.1.99 tiktoken>=0.5.0
pip install pandas>=2.0.0 numpy>=1.24.0 scipy>=1.11.0 scikit-learn>=1.3.0
pip install pillow>=10.0.0 opencv-python>=4.8.0
pip install tqdm>=4.65.0 pyyaml>=6.0
pip install kaggle>=1.5.0 huggingface-hub>=0.21.0

# Go back to root
cd ..
```

### Option B: Use Conda (Alternative)

```bash
# If you prefer conda, create environment from YAML
cd BASELINE_SFT_QWEN/requirements
conda env create -f requirements_image_sft.yml
conda activate image_sft_env
cd ../..
```

---

## Step 7: Set Up Kaggle API (for Dataset Downloads)

```bash
# Create .kaggle directory
mkdir -p ~/.kaggle

# You'll need to upload your kaggle.json file
# On your local machine, download kaggle.json from Kaggle account settings
# Then upload it:
# scp ~/Downloads/kaggle.json hrishikesh@hpc01:~/.kaggle/

# Set permissions
chmod 600 ~/.kaggle/kaggle.json
```

---

## Step 8: Test Scripts with Minimal Samples

### Test 1: Image SFT (1 epoch, minimal batch)

```bash
cd BASELINE_SFT_QWEN

# Run with 1 epoch, batch size 1 (will auto-download dataset)
python image_sft.py \
    --epochs 1 \
    --batch-size 1 \
    --output-dir ./test_outputs/image_sft_test

# Check if it runs without errors
echo "Exit code: $?"
```

### Test 2: Text SFT (1 epoch, minimal batch)

```bash
# Run with 1 epoch, batch size 1
python text_sft.py \
    --epochs 1 \
    --batch-size 1 \
    --output-dir ./test_outputs/text_sft_test

# Check if it runs without errors
echo "Exit code: $?"
```

### Test 3: Video SFT (1 epoch, minimal batch)

```bash
# Run with 1 epoch, batch size 1
python video_sft.py \
    --epochs 1 \
    --batch-size 1 \
    --output-dir ./test_outputs/video_sft_test

# Check if it runs without errors
echo "Exit code: $?"
```

### Test 4: Image ZSL (1 sample)

```bash
cd ../BASELINE_ZSL_QWEN

# First, create a minimal test CSV and image
mkdir -p test_data/images
echo "Image Index,Finding Labels,Patient ID" > test_data/test.csv
echo "test_image.png,No Finding,1" >> test_data/test.csv

# Create a dummy image
python -c "from PIL import Image; Image.new('RGB', (256, 256), color='white').save('test_data/images/test_image.png')"

# Run ZSL test
python image_zsl.py \
    --data test_data/test.csv \
    --image-dir test_data/images \
    --max-samples 1 \
    --output-dir ./test_outputs/image_zsl_test

echo "Exit code: $?"
```

### Test 5: Text ZSL (1 sample)

```bash
# Create minimal test CSV
mkdir -p test_data
cat > test_data/test_framingham.csv << 'EOF'
male,age,education,currentSmoker,cigsPerDay,BPMeds,prevalentStroke,prevalentHyp,diabetes,totChol,sysBP,diaBP,BMI,heartRate,glucose,TenYearCHD
1,45,3,0,0,0,0,1,0,200,120,80,25.0,70,100,0
EOF

# Run ZSL test
python text_zsl.py \
    --data test_data/test_framingham.csv \
    --max-samples 1 \
    --output-dir ./test_outputs/text_zsl_test

echo "Exit code: $?"
```

### Test 6: Video ZSL (1 sample)

```bash
# Create minimal test CSV
cat > test_data/test_video.csv << 'EOF'
FileName,EF
test_video.avi,55.0
EOF

# Create dummy video directory (script will handle missing video gracefully)
mkdir -p test_data/videos

# Run ZSL test
python video_zsl.py \
    --data test_data/test_video.csv \
    --video-dir test_data/videos \
    --max-samples 1 \
    --output-dir ./test_outputs/video_zsl_test

echo "Exit code: $?"
```

---

## Step 9: Check Test Results

```bash
# Check if outputs were created
ls -la BASELINE_SFT_QWEN/test_outputs/*/results/
ls -la BASELINE_ZSL_QWEN/test_outputs/*/results/

# Check logs for any errors
tail -50 BASELINE_SFT_QWEN/test_outputs/*/logs/*.log
tail -50 BASELINE_ZSL_QWEN/test_outputs/*/logs/*.log
```

---

## Step 10: Submit Real Jobs via SLURM

Once testing is successful, submit jobs using the SLURM scripts:

```bash
# Navigate to slurm directory
cd BASELINE_SFT_QWEN/slurm

# Submit image SFT job
sbatch job_image_sft.slurm

# Check job status
squeue -u $USER

# View job output (after it starts)
# tail -f logs/image_sft_<jobid>.out
```

---

## Quick Test Script (All-in-One)

Save this as `quick_test.sh` and run it:

```bash
#!/bin/bash
# Quick test all scripts

set -e  # Exit on error

echo "=== Testing Image SFT ==="
cd BASELINE_SFT_QWEN
python image_sft.py --epochs 1 --batch-size 1 --output-dir ./test_outputs/image_sft_test || echo "Image SFT failed"
cd ..

echo "=== Testing Text SFT ==="
cd BASELINE_SFT_QWEN
python text_sft.py --epochs 1 --batch-size 1 --output-dir ./test_outputs/text_sft_test || echo "Text SFT failed"
cd ..

echo "=== Testing Video SFT ==="
cd BASELINE_SFT_QWEN
python video_sft.py --epochs 1 --batch-size 1 --output-dir ./test_outputs/video_sft_test || echo "Video SFT failed"
cd ..

echo "=== All tests completed ==="
```

Make it executable and run:
```bash
chmod +x quick_test.sh
./quick_test.sh
```

---

## Troubleshooting

### If you get "module not found" errors:
```bash
# Make sure venv is activated
source venv_cardio/bin/activate

# Reinstall missing packages
pip install <package_name>
```

### If you get CUDA errors:
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

# Make sure you're on a GPU node
nvidia-smi
```

### If datasets fail to download:
```bash
# Check Kaggle API setup
kaggle datasets list

# Verify kaggle.json is in place
ls -la ~/.kaggle/kaggle.json
```

### If you run out of disk space:
```bash
# Check disk usage
df -h

# Clean up test outputs if needed
rm -rf test_outputs/
```

---

## Important Notes

1. **Scratch Directory**: Files in scratch are deleted after 15 days. Move important results to your home directory or permanent storage.

2. **Job Limits**: You can only have 1 job in queue, max 2 jobs on gpu_h100_4 partition.

3. **Interactive Jobs**: Always use interactive SLURM jobs (`srun`) for package installation and testing.

4. **Environment Persistence**: The virtual environment will persist in your home directory. Activate it each time you log in:
   ```bash
   source ~/cardio/venv_cardio/bin/activate
   ```

---

## Next Steps After Testing

Once all tests pass:
1. Update SLURM scripts with correct paths
2. Submit full training jobs
3. Monitor jobs with `squeue -u $USER`
4. Check results in `outputs/` directories
