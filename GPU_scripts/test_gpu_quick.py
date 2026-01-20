#!/usr/bin/env python3
"""
=============================================================================
QUICK GPU TEST SCRIPT
=============================================================================
Fast test to verify GPU is working correctly.
Run this first on HPC node before submitting long jobs.

Usage:
    python test_gpu_quick.py
=============================================================================
"""

import sys

def main():
    print("="*50)
    print("QUICK GPU TEST")
    print("="*50)
    
    # Test PyTorch import
    try:
        import torch
        print(f"✓ PyTorch version: {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        sys.exit(1)
    
    # Test CUDA
    if not torch.cuda.is_available():
        print("✗ CUDA not available!")
        sys.exit(1)
    print(f"✓ CUDA available: {torch.version.cuda}")
    
    # GPU info
    gpu_count = torch.cuda.device_count()
    print(f"✓ GPU count: {gpu_count}")
    
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / 1e9
        print(f"  GPU {i}: {props.name} ({mem_gb:.1f} GB)")
    
    # Test tensor operations
    print("\nTesting tensor operations...")
    try:
        x = torch.randn(1000, 1000, device="cuda")
        y = torch.matmul(x, x)
        z = y.sum().item()
        print(f"✓ Matrix multiply: OK")
    except Exception as e:
        print(f"✗ Matrix multiply failed: {e}")
        sys.exit(1)
    
    # Test memory allocation
    try:
        big_tensor = torch.randn(5000, 5000, device="cuda")
        del big_tensor
        torch.cuda.empty_cache()
        print(f"✓ Memory allocation: OK")
    except Exception as e:
        print(f"✗ Memory allocation failed: {e}")
        sys.exit(1)
    
    # Test bfloat16
    try:
        x = torch.randn(100, 100, dtype=torch.bfloat16, device="cuda")
        y = torch.matmul(x, x)
        print(f"✓ BFloat16 support: OK")
    except Exception as e:
        print(f"! BFloat16 not supported: {e}")
    
    print("\n" + "="*50)
    print("✅ GPU TEST PASSED - READY FOR TRAINING!")
    print("="*50)


if __name__ == "__main__":
    main()
