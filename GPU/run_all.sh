#!/bin/bash
# ============================================================================
# CARDIO PROJECT - MASTER RUN SCRIPT
# ============================================================================
# This script shows how to submit all experiments
#
# Usage:
#   ./run_all.sh [mode]
#
# Modes:
#   test      - Run with small samples for testing (default)
#   full      - Run on full datasets
#   sft       - Run only SFT experiments
#   zeroshot  - Run only zero-shot experiments
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/config.sh"

MODE="${1:-test}"

# Create logs directory
mkdir -p "$LOGS_ROOT"/{sft,zero_shot}/{image,video,text}

echo "============================================================"
echo "CARDIO PROJECT - EXPERIMENT LAUNCHER"
echo "============================================================"
echo "Mode: $MODE"
echo "Project Root: $PROJECT_ROOT"
echo "============================================================"
echo ""

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

submit_job() {
    local script=$1
    local name=$2
    shift 2
    local extra_args="$@"
    
    echo "Submitting: $name"
    echo "  Script: $script"
    echo "  Extra args: $extra_args"
    
    # Submit and capture job ID
    JOB_ID=$(sbatch $extra_args "$script" | awk '{print $4}')
    echo "  Job ID: $JOB_ID"
    echo ""
}

# ============================================================================
# TEST MODE - Small samples for quick testing
# ============================================================================

if [[ "$MODE" == "test" ]]; then
    echo "Running in TEST mode (small samples)"
    echo "------------------------------------------------------------"
    echo ""
    
    # Zero-shot tests (faster, run first)
    echo "=== ZERO-SHOT EXPERIMENTS (Test) ==="
    
    NUM_SAMPLES=30 sbatch "$SCRIPT_DIR/run_zeroshot_image.sh"
    NUM_SAMPLES=30 sbatch "$SCRIPT_DIR/run_zeroshot_video.sh"
    NUM_SAMPLES=100 sbatch "$SCRIPT_DIR/run_zeroshot_text.sh"
    
    # SFT tests
    echo ""
    echo "=== SFT EXPERIMENTS (Test) ==="
    
    MAX_SAMPLES=500 NUM_EPOCHS=1 sbatch "$SCRIPT_DIR/run_sft_image.sh"
    MAX_SAMPLES=200 NUM_EPOCHS=1 sbatch "$SCRIPT_DIR/run_sft_video.sh"
    MAX_SAMPLES=500 NUM_EPOCHS=2 sbatch "$SCRIPT_DIR/run_sft_text.sh"

# ============================================================================
# FULL MODE - Complete datasets
# ============================================================================

elif [[ "$MODE" == "full" ]]; then
    echo "Running in FULL mode (complete datasets)"
    echo "------------------------------------------------------------"
    echo ""
    
    # Zero-shot on full data
    echo "=== ZERO-SHOT EXPERIMENTS (Full) ==="
    
    sbatch "$SCRIPT_DIR/run_zeroshot_image.sh"
    sbatch "$SCRIPT_DIR/run_zeroshot_video.sh"
    sbatch "$SCRIPT_DIR/run_zeroshot_text.sh"
    
    # SFT on full data
    echo ""
    echo "=== SFT EXPERIMENTS (Full) ==="
    
    sbatch "$SCRIPT_DIR/run_sft_image.sh"
    sbatch "$SCRIPT_DIR/run_sft_video.sh"
    sbatch "$SCRIPT_DIR/run_sft_text.sh"

# ============================================================================
# SFT ONLY MODE
# ============================================================================

elif [[ "$MODE" == "sft" ]]; then
    echo "Running SFT experiments only"
    echo "------------------------------------------------------------"
    echo ""
    
    sbatch "$SCRIPT_DIR/run_sft_image.sh"
    sbatch "$SCRIPT_DIR/run_sft_video.sh"
    sbatch "$SCRIPT_DIR/run_sft_text.sh"

# ============================================================================
# ZERO-SHOT ONLY MODE
# ============================================================================

elif [[ "$MODE" == "zeroshot" ]]; then
    echo "Running Zero-Shot experiments only"
    echo "------------------------------------------------------------"
    echo ""
    
    sbatch "$SCRIPT_DIR/run_zeroshot_image.sh"
    sbatch "$SCRIPT_DIR/run_zeroshot_video.sh"
    sbatch "$SCRIPT_DIR/run_zeroshot_text.sh"

else
    echo "Unknown mode: $MODE"
    echo "Valid modes: test, full, sft, zeroshot"
    exit 1
fi

echo ""
echo "============================================================"
echo "All jobs submitted!"
echo ""
echo "Monitor jobs:"
echo "  squeue -u \$USER"
echo ""
echo "Check logs:"
echo "  tail -f $LOGS_ROOT/*/latest.out"
echo ""
echo "Cancel all jobs:"
echo "  scancel -u \$USER"
echo "============================================================"
