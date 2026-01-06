
#!/bin/bash

# SLURM 
export SLURM_ACCOUNT="YOUR_ACCOUNT_NAME"        
export SLURM_PARTITION="gpu"                    
export USER_EMAIL=" "   


export CONDA_ENV_NAME="cardio_env"             

# Base Paths
export PROJECT_ROOT="$HOME/cardio"              # Project root directory
export DATA_ROOT="$PROJECT_ROOT/data"           # All datasets go here
export RESULTS_ROOT="$PROJECT_ROOT/results"     # All results go here
export LOGS_ROOT="$PROJECT_ROOT/logs"           # All logs go here
export CHECKPOINTS_ROOT="$PROJECT_ROOT/checkpoints"  # Model checkpoints

# Dataset Paths (all under DATA_ROOT)
export NIH_DATA_PATH="$DATA_ROOT/nih-chest-xrays"
export ECHONET_DATA_PATH="$DATA_ROOT/EchoNet-Dynamic"
export FRAMINGHAM_DATA_PATH="$DATA_ROOT/framingham"

# Model Settings
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export TRITON_CACHE_DIR="$PROJECT_ROOT/.cache/triton"

# HuggingFace Token (if needed for gated models)
export HF_TOKEN="YOUR_HF_TOKEN_HERE"


# Create necessary directories
mkdir -p "$DATA_ROOT" "$RESULTS_ROOT" "$LOGS_ROOT" "$CHECKPOINTS_ROOT"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR"
mkdir -p "$NIH_DATA_PATH" "$ECHONET_DATA_PATH" "$FRAMINGHAM_DATA_PATH"

echo "Configuration loaded successfully!"
echo "  Project Root: $PROJECT_ROOT"
echo "  Data Root: $DATA_ROOT"
echo "  Results Root: $RESULTS_ROOT"
