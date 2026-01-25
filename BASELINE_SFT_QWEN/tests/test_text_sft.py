#!/usr/bin/env python3
"""
=============================================================================
TEST SCRIPT FOR TEXT SFT
=============================================================================
Tests all functions in text_sft.py to ensure they work correctly.
Run: python test_text_sft.py
=============================================================================
"""

import os
import sys
import unittest
import tempfile
import shutil

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import torch
import numpy as np
import pandas as pd

# Import functions from text_sft
try:
    from text_sft import (
    Config, set_seed, get_random_states, set_random_states,
    setup_logging, row_to_clinical_text, FraminghamDataset,
    prepare_data, load_model, save_checkpoint, load_checkpoint,
    compute_metrics, parse_prediction, generate_prediction
    )
except ImportError as e:
    print(f"Warning: Could not import from text_sft: {e}")
    print("Make sure you're running from the correct directory")
    sys.exit(1)


class TestTextSFT(unittest.TestCase):
    """Test cases for text SFT functions"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create dummy CSV
        self.test_csv_path = os.path.join(self.temp_dir, "test_framingham.csv")
        df = pd.DataFrame({
            "male": [1, 0],
            "age": [50, 45],
            "education": [3, 2],
            "currentSmoker": [1, 0],
            "cigsPerDay": [20, 0],
            "BPMeds": [0, 1],
            "prevalentStroke": [0, 0],
            "prevalentHyp": [1, 0],
            "diabetes": [0, 0],
            "totChol": [200, 180],
            "sysBP": [140, 120],
            "diaBP": [90, 80],
            "BMI": [25.0, 22.0],
            "heartRate": [70, 65],
            "glucose": [100, 95],
            "TenYearCHD": [1, 0]
        })
        df.to_csv(self.test_csv_path, index=False)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir)
    
    def test_config(self):
        """Test Config dataclass"""
        config = Config(project_root=self.temp_dir)
        config.__post_init__()
        
        self.assertEqual(config.model_key, "qwen2.5-3b")
        self.assertTrue(os.path.exists(config.checkpoint_dir))
        self.assertTrue(os.path.exists(config.datasets_dir))
        self.assertTrue(os.path.exists(config.results_dir))
        self.assertTrue(os.path.exists(config.logs_dir))
    
    def test_set_seed(self):
        """Test seed setting"""
        set_seed(42)
        val1 = np.random.rand()
        set_seed(42)
        val2 = np.random.rand()
        self.assertEqual(val1, val2)
    
    def test_row_to_clinical_text(self):
        """Test clinical text conversion"""
        row = pd.Series({
            "male": 1, "age": 50, "education": 3,
            "currentSmoker": 1, "cigsPerDay": 20,
            "sysBP": 140, "diaBP": 90, "BMI": 25.0,
            "heartRate": 70, "totChol": 200, "glucose": 100
        })
        text = row_to_clinical_text(row)
        self.assertIn("Male", text)
        self.assertIn("50", text)
        self.assertIn("Smoking", text)
    
    def test_parse_prediction(self):
        """Test prediction parsing"""
        self.assertEqual(parse_prediction("1"), 1)
        self.assertEqual(parse_prediction("0"), 0)
        self.assertEqual(parse_prediction("The answer is 1"), 1)
        self.assertEqual(parse_prediction("high risk"), 1)
        self.assertEqual(parse_prediction("low risk"), 0)
    
    def test_compute_metrics(self):
        """Test metrics computation"""
        y_true = [1, 0, 1, 0]
        y_pred = [1, 0, 1, 1]
        metrics = compute_metrics(y_true, y_pred)
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("f1", metrics)
    
    def test_setup_logging(self):
        """Test logging setup"""
        log_dir = os.path.join(self.temp_dir, "logs")
        logger = setup_logging(log_dir, "test")
        self.assertIsNotNone(logger)
        self.assertTrue(os.path.exists(log_dir))


def test_all_functions():
    """Run all tests"""
    print("="*60)
    print("RUNNING TEXT SFT TESTS")
    print("="*60)
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestTextSFT)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("="*60)
    if result.wasSuccessful():
        print("✓ All tests passed!")
    else:
        print(f"✗ {len(result.failures)} failures, {len(result.errors)} errors")
    print("="*60)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = test_all_functions()
    sys.exit(0 if success else 1)
