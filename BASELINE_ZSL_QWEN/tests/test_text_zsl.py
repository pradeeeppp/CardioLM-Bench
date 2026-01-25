#!/usr/bin/env python3
"""
=============================================================================
TEST SCRIPT FOR TEXT ZSL
=============================================================================
Tests all functions in text_zsl.py to ensure they work correctly.
Run: python test_text_zsl.py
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

import numpy as np
import pandas as pd

# Import functions from text_zsl
try:
    from text_zsl import (
        Config, set_seed, setup_logging,
        parse_prediction, compute_metrics
    )
except ImportError as e:
    print(f"Warning: Could not import from text_zsl: {e}")
    print("Make sure you're running from the correct directory")
    sys.exit(1)


class TestTextZSL(unittest.TestCase):
    """Test cases for text ZSL functions"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir)
    
    def test_config(self):
        """Test Config dataclass"""
        config = Config(output_dir=self.temp_dir)
        config.__post_init__()
        
        self.assertEqual(config.model_key, "qwen2.5-3b")
        self.assertTrue(os.path.exists(config.results_dir))
        self.assertTrue(os.path.exists(config.logs_dir))
        self.assertTrue(os.path.exists(config.datasets_dir))
    
    def test_parse_prediction(self):
        """Test prediction parsing"""
        pred1 = parse_prediction("1")
        self.assertEqual(pred1, 1)
        
        pred2 = parse_prediction("0")
        self.assertEqual(pred2, 0)
        
        pred3 = parse_prediction("high risk")
        self.assertEqual(pred3, 1)
    
    def test_compute_metrics(self):
        """Test metrics computation"""
        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 1, 1]
        metrics = compute_metrics(y_true, y_pred)
        self.assertIn("accuracy", metrics)
        self.assertIn("f1", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)


if __name__ == "__main__":
    unittest.main()
