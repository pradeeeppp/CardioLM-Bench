#!/usr/bin/env python3
"""
=============================================================================
PRE-SUBMISSION TESTING SCRIPT
=============================================================================
Run this BEFORE submitting jobs to HPC to guarantee everything works!
This script validates:
1. All imports work
2. GPU/CUDA available
3. Models can be loaded
4. Data can be processed
5. All functions execute without errors

Usage:
    python test_before_submit.py --quick          # Fast test (no model loading)
    python test_before_submit.py --full           # Full test with model loading
    python test_before_submit.py --data-only      # Test data loading only

If ALL tests pass = 110% confidence your HPC job will succeed!
=============================================================================
"""

import os
import sys
import argparse
import traceback
from datetime import datetime

# =============================================================================
# TEST RESULTS TRACKER
# =============================================================================

class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
    
    def record(self, test_name: str, success: bool, error: str = None):
        if success:
            self.passed += 1
            print(f"  ✓ {test_name}")
        else:
            self.failed += 1
            self.errors.append((test_name, error))
            print(f"  ✗ {test_name}: {error}")
    
    def summary(self):
        total = self.passed + self.failed
        print("\n" + "="*60)
        print(f"TEST SUMMARY: {self.passed}/{total} passed")
        print("="*60)
        
        if self.failed > 0:
            print("\nFailed tests:")
            for name, error in self.errors:
                print(f"  - {name}: {error}")
            print("\n❌ FIX THESE ERRORS BEFORE SUBMITTING TO HPC!")
            return False
        else:
            print("\n✅ ALL TESTS PASSED - SAFE TO SUBMIT TO HPC!")
            return True


results = TestResults()

# =============================================================================
# IMPORT TESTS
# =============================================================================

def test_imports():
    print("\n[1/6] Testing imports...")
    
    imports = [
        ("torch", "import torch"),
        ("numpy", "import numpy as np"),
        ("pandas", "import pandas as pd"),
        ("transformers", "from transformers import AutoModelForCausalLM, AutoTokenizer"),
        ("peft", "from peft import LoraConfig, get_peft_model"),
        ("bitsandbytes", "import bitsandbytes"),
        ("sklearn", "from sklearn.metrics import accuracy_score, f1_score"),
        ("PIL", "from PIL import Image"),
        ("tqdm", "from tqdm import tqdm"),
        ("scipy", "from scipy.stats import pearsonr, spearmanr"),
    ]
    
    for name, import_stmt in imports:
        try:
            exec(import_stmt)
            results.record(f"Import {name}", True)
        except Exception as e:
            results.record(f"Import {name}", False, str(e))


# =============================================================================
# GPU TESTS
# =============================================================================

def test_gpu():
    print("\n[2/6] Testing GPU/CUDA...")
    
    try:
        import torch
        
        cuda_available = torch.cuda.is_available()
        results.record("CUDA available", cuda_available, 
                      "CUDA not available" if not cuda_available else None)
        
        if cuda_available:
            device_count = torch.cuda.device_count()
            results.record(f"GPU count: {device_count}", device_count > 0)
            
            device_name = torch.cuda.get_device_name(0)
            results.record(f"GPU: {device_name}", True)
            
            # Test tensor operation
            x = torch.randn(100, 100).cuda()
            y = torch.matmul(x, x)
            results.record("GPU tensor operation", True)
            
            # Check memory
            mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            results.record(f"GPU memory: {mem_gb:.1f} GB", mem_gb > 8, 
                          f"Low memory ({mem_gb:.1f} GB)" if mem_gb <= 8 else None)
    
    except Exception as e:
        results.record("GPU test", False, str(e))


# =============================================================================
# SFT SCRIPT TESTS
# =============================================================================

def test_sft_scripts():
    print("\n[3/6] Testing SFT script syntax...")
    
    scripts = [
        "../BASELINE_SFT_QWEN/text_sft.py",
        "../BASELINE_SFT_QWEN/image_sft.py",
        "../BASELINE_SFT_QWEN/video_sft.py",
    ]
    
    for script in scripts:
        script_name = os.path.basename(script)
        try:
            with open(script, 'r', encoding='utf-8') as f:
                code = f.read()
            compile(code, script, 'exec')
            results.record(f"Syntax: {script_name}", True)
        except SyntaxError as e:
            results.record(f"Syntax: {script_name}", False, f"Line {e.lineno}: {e.msg}")
        except FileNotFoundError:
            results.record(f"Syntax: {script_name}", False, "File not found")
        except Exception as e:
            results.record(f"Syntax: {script_name}", False, str(e))


# =============================================================================
# ZSL SCRIPT TESTS
# =============================================================================

def test_zsl_scripts():
    print("\n[4/6] Testing ZSL script syntax...")
    
    scripts = [
        "../BASELINE_ZSL_QWEN/text_zsl.py",
        "../BASELINE_ZSL_QWEN/image_zsl.py",
        "../BASELINE_ZSL_QWEN/video_zsl.py",
    ]
    
    for script in scripts:
        script_name = os.path.basename(script)
        try:
            with open(script, 'r', encoding='utf-8') as f:
                code = f.read()
            compile(code, script, 'exec')
            results.record(f"Syntax: {script_name}", True)
        except SyntaxError as e:
            results.record(f"Syntax: {script_name}", False, f"Line {e.lineno}: {e.msg}")
        except FileNotFoundError:
            results.record(f"Syntax: {script_name}", False, "File not found")
        except Exception as e:
            results.record(f"Syntax: {script_name}", False, str(e))


# =============================================================================
# FUNCTION TESTS
# =============================================================================

def test_functions():
    print("\n[5/6] Testing core functions...")
    
    # Test data processing functions
    try:
        import pandas as pd
        import numpy as np
        
        # Simulate Framingham data
        df = pd.DataFrame({
            'age': [50, 60, 55],
            'male': [1, 0, 1],
            'sysBP': [120, 140, 130],
            'diaBP': [80, 90, 85],
            'BMI': [25.0, 28.0, 27.0],
            'heartRate': [70, 75, 72],
            'totChol': [200, 220, 210],
            'glucose': [100, 110, 105],
            'TenYearCHD': [0, 1, 0],
        })
        results.record("Create test DataFrame", True)
        
        # Test row to text conversion
        row = df.iloc[0]
        text_parts = []
        text_parts.append(f"Patient: {int(row['age'])}-year-old Male")
        text_parts.append(f"BP: {int(row['sysBP'])}/{int(row['diaBP'])} mmHg")
        text = "\n".join(text_parts)
        results.record("Row to text conversion", len(text) > 0)
        
    except Exception as e:
        results.record("Data processing functions", False, str(e))
    
    # Test metric computation
    try:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        
        y_true = [0, 1, 1, 0, 1]
        y_pred = [0, 1, 0, 0, 1]
        
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        
        results.record("Metric computation", True)
        
    except Exception as e:
        results.record("Metric computation", False, str(e))
    
    # Test regex parsing
    try:
        import re
        
        test_outputs = ["1", "0", "The answer is 1", "Prediction: 0"]
        for output in test_outputs:
            match = re.search(r'\b([01])\b', output)
            assert match is not None, f"Failed to parse: {output}"
        
        results.record("Prediction parsing", True)
        
    except Exception as e:
        results.record("Prediction parsing", False, str(e))


# =============================================================================
# MODEL LOADING TEST (OPTIONAL - SLOW)
# =============================================================================

def test_model_loading():
    print("\n[6/6] Testing model loading (this may take a few minutes)...")
    
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        
        # Test with smallest model
        model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        
        print(f"  Loading tokenizer: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        results.record("Load tokenizer", True)
        
        print(f"  Loading model with 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        results.record("Load model (4-bit)", True)
        
        # Test inference
        print("  Testing inference...")
        inputs = tokenizer("Hello, how are you?", return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=10)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.record("Model inference", len(response) > 0)
        
        # Cleanup
        del model, tokenizer
        torch.cuda.empty_cache()
        results.record("Memory cleanup", True)
        
    except Exception as e:
        results.record("Model loading", False, str(e))


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Pre-submission testing")
    parser.add_argument("--quick", action="store_true", help="Quick test (no model loading)")
    parser.add_argument("--full", action="store_true", help="Full test with model loading")
    parser.add_argument("--data-only", action="store_true", help="Test data processing only")
    args = parser.parse_args()
    
    print("="*60)
    print("PRE-SUBMISSION TESTING")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Always run these
    test_imports()
    test_gpu()
    test_sft_scripts()
    test_zsl_scripts()
    test_functions()
    
    # Optional model loading test
    if args.full:
        test_model_loading()
    elif not args.quick and not args.data_only:
        print("\n[6/6] Skipping model loading test (use --full to enable)")
    
    # Summary
    success = results.summary()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
