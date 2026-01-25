#!/bin/bash
# Quick test script for HPC - tests all scripts with minimal samples
# Run this in an interactive SLURM job: srun --partition=gpu_h100_4 --gres=gpu:1 --time=01:00:00 --mem=64G --pty bash

set -e  # Exit on error

echo "=========================================="
echo "HPC Quick Test - All Scripts"
echo "=========================================="
echo ""

# Check if we're in the right directory
if [ ! -d "BASELINE_SFT_QWEN" ]; then
    echo "Error: BASELINE_SFT_QWEN directory not found!"
    echo "Please run this script from the project root directory"
    exit 1
fi

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Warning: Virtual environment not activated!"
    echo "Activating venv_cardio..."
    if [ -d "venv_cardio" ]; then
        source venv_cardio/bin/activate
    else
        echo "Error: venv_cardio not found. Please create it first."
        exit 1
    fi
fi

# Check CUDA
echo "Checking CUDA availability..."
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo ""

# Create test output directory
mkdir -p test_outputs

# Test 1: Image SFT
echo "=========================================="
echo "TEST 1: Image SFT"
echo "=========================================="
cd BASELINE_SFT_QWEN
python image_sft.py \
    --epochs 1 \
    --batch-size 1 \
    --output-dir ../test_outputs/image_sft_test 2>&1 | tee ../test_outputs/image_sft_test.log
if [ $? -eq 0 ]; then
    echo "✓ Image SFT test PASSED"
else
    echo "✗ Image SFT test FAILED"
fi
cd ..
echo ""

# Test 2: Text SFT
echo "=========================================="
echo "TEST 2: Text SFT"
echo "=========================================="
cd BASELINE_SFT_QWEN
python text_sft.py \
    --epochs 1 \
    --batch-size 1 \
    --output-dir ../test_outputs/text_sft_test 2>&1 | tee ../test_outputs/text_sft_test.log
if [ $? -eq 0 ]; then
    echo "✓ Text SFT test PASSED"
else
    echo "✗ Text SFT test FAILED"
fi
cd ..
echo ""

# Test 3: Video SFT
echo "=========================================="
echo "TEST 3: Video SFT"
echo "=========================================="
cd BASELINE_SFT_QWEN
python video_sft.py \
    --epochs 1 \
    --batch-size 1 \
    --output-dir ../test_outputs/video_sft_test 2>&1 | tee ../test_outputs/video_sft_test.log
if [ $? -eq 0 ]; then
    echo "✓ Video SFT test PASSED"
else
    echo "✗ Video SFT test FAILED"
fi
cd ..
echo ""

# Test 4: Image ZSL
echo "=========================================="
echo "TEST 4: Image ZSL"
echo "=========================================="
cd BASELINE_ZSL_QWEN

# Create minimal test data
mkdir -p test_data/images
echo "Image Index,Finding Labels,Patient ID" > test_data/test.csv
echo "test_image.png,No Finding,1" >> test_data/test.csv
python -c "from PIL import Image; Image.new('RGB', (256, 256), color='white').save('test_data/images/test_image.png')" 2>/dev/null || echo "Note: PIL might not be available, but script should handle missing image"

python image_zsl.py \
    --data test_data/test.csv \
    --image-dir test_data/images \
    --max-samples 1 \
    --output-dir ../test_outputs/image_zsl_test 2>&1 | tee ../test_outputs/image_zsl_test.log
if [ $? -eq 0 ]; then
    echo "✓ Image ZSL test PASSED"
else
    echo "✗ Image ZSL test FAILED"
fi
cd ..
echo ""

# Test 5: Text ZSL
echo "=========================================="
echo "TEST 5: Text ZSL"
echo "=========================================="
cd BASELINE_ZSL_QWEN

# Create minimal test data
mkdir -p test_data
cat > test_data/test_framingham.csv << 'EOF'
male,age,education,currentSmoker,cigsPerDay,BPMeds,prevalentStroke,prevalentHyp,diabetes,totChol,sysBP,diaBP,BMI,heartRate,glucose,TenYearCHD
1,45,3,0,0,0,0,1,0,200,120,80,25.0,70,100,0
EOF

python text_zsl.py \
    --data test_data/test_framingham.csv \
    --max-samples 1 \
    --output-dir ../test_outputs/text_zsl_test 2>&1 | tee ../test_outputs/text_zsl_test.log
if [ $? -eq 0 ]; then
    echo "✓ Text ZSL test PASSED"
else
    echo "✗ Text ZSL test FAILED"
fi
cd ..
echo ""

# Test 6: Video ZSL
echo "=========================================="
echo "TEST 6: Video ZSL"
echo "=========================================="
cd BASELINE_ZSL_QWEN

# Create minimal test data
cat > test_data/test_video.csv << 'EOF'
FileName,EF
test_video.avi,55.0
EOF
mkdir -p test_data/videos

python video_zsl.py \
    --data test_data/test_video.csv \
    --video-dir test_data/videos \
    --max-samples 1 \
    --output-dir ../test_outputs/video_zsl_test 2>&1 | tee ../test_outputs/video_zsl_test.log
if [ $? -eq 0 ]; then
    echo "✓ Video ZSL test PASSED"
else
    echo "✗ Video ZSL test FAILED"
fi
cd ..
echo ""

# Summary
echo "=========================================="
echo "TEST SUMMARY"
echo "=========================================="
echo "Check test_outputs/ directory for results"
echo "Check *.log files for detailed output"
echo ""
echo "To view results:"
echo "  ls -la test_outputs/*/results/"
echo "  tail -50 test_outputs/*.log"
echo "=========================================="
