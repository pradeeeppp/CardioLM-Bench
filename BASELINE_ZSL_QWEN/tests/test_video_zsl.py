#!/usr/bin/env python3
"""
=============================================================================
TEST SCRIPT FOR VIDEO ZSL
=============================================================================
Tests all functions in video_zsl.py to ensure they work correctly.
Run: python test_video_zsl.py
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

# Import functions from video_zsl
try:
    from video_zsl import (
        Config, set_seed, setup_logging,
        parse_ef, compute_metrics
    )
except ImportError as e:
    print(f"Warning: Could not import from video_zsl: {e}")
    print("Make sure you're running from the correct directory")
    sys.exit(1)


class TestVideoZSL(unittest.TestCase):
    """Test cases for video ZSL functions"""
    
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
    
    def test_parse_ef(self):
        """Test EF parsing"""
        ef1 = parse_ef("55%")
        self.assertEqual(ef1, 55.0)
        
        ef2 = parse_ef("EF: 60")
        self.assertEqual(ef2, 60.0)
    
    def test_compute_metrics(self):
        """Test metrics computation"""
        y_true = [50.0, 60.0, 55.0]
        y_pred = [52.0, 58.0, 56.0]
        metrics = compute_metrics(y_true, y_pred)
        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("r2", metrics)
        self.assertIn("pearson_r", metrics)


if __name__ == "__main__":
    unittest.main()
