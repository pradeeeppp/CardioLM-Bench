#!/usr/bin/env python3
"""
=============================================================================
TEST SCRIPT FOR IMAGE ZSL
=============================================================================
Tests all functions in image_zsl.py to ensure they work correctly.
Run: python test_image_zsl.py
=============================================================================
"""

import os
import sys
import unittest
import tempfile
import shutil
from pathlib import Path

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

import torch
import numpy as np
import pandas as pd
from PIL import Image

# Import functions from image_zsl
try:
    from image_zsl import (
        Config, set_seed, setup_logging,
        parse_findings, findings_to_binary, binary_to_findings,
        parse_conditions, compute_metrics
    )
except ImportError as e:
    print(f"Warning: Could not import from image_zsl: {e}")
    print("Make sure you're running from the correct directory")
    sys.exit(1)


class TestImageZSL(unittest.TestCase):
    """Test cases for image ZSL functions"""
    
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
        
        self.assertEqual(config.model_key, "qwen2-vl-2b")
        self.assertTrue(os.path.exists(config.results_dir))
        self.assertTrue(os.path.exists(config.logs_dir))
        self.assertTrue(os.path.exists(config.datasets_dir))
    
    def test_set_seed(self):
        """Test seed setting"""
        set_seed(42)
        val1 = np.random.rand()
        set_seed(42)
        val2 = np.random.rand()
        self.assertEqual(val1, val2)
    
    def test_parse_findings(self):
        """Test findings parsing"""
        findings = parse_findings("Atelectasis|Cardiomegaly")
        self.assertIn("Atelectasis", findings)
        self.assertIn("Cardiomegaly", findings)
    
    def test_findings_to_binary(self):
        """Test binary conversion"""
        findings = ["Atelectasis", "Cardiomegaly"]
        binary = findings_to_binary(findings)
        self.assertEqual(binary.sum(), 2.0)
    
    def test_parse_conditions(self):
        """Test condition parsing from text"""
        text = "The chest X-ray shows Atelectasis and Cardiomegaly"
        conditions = parse_conditions(text)
        self.assertIn("Atelectasis", conditions)
    
    def test_compute_metrics(self):
        """Test metrics computation"""
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[1, 0, 1], [0, 1, 0]])
        metrics = compute_metrics(y_true, y_pred)
        self.assertIn("macro_f1", metrics)
        self.assertIn("micro_f1", metrics)


if __name__ == "__main__":
    unittest.main()
