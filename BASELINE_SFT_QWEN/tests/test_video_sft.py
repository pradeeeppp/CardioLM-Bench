#!/usr/bin/env python3
"""
=============================================================================
TEST SCRIPT FOR VIDEO SFT
=============================================================================
Tests all functions in video_sft.py to ensure they work correctly.
Run: python test_video_sft.py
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

# Import functions from video_sft
try:
    from video_sft import (
    Config, set_seed, get_random_states, set_random_states,
    setup_logging, get_ef_category, extract_frames_from_video,
    EchoNetTextDataset, EchoNetVisionDataset, VisionCollator,
    prepare_data, load_model, save_checkpoint, load_checkpoint,
    compute_regression_metrics
    )
except ImportError as e:
    print(f"Warning: Could not import from video_sft: {e}")
    print("Make sure you're running from the correct directory")
    sys.exit(1)


class TestVideoSFT(unittest.TestCase):
    """Test cases for video SFT functions"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create dummy CSV
        self.test_csv_path = os.path.join(self.temp_dir, "test_filelist.csv")
        df = pd.DataFrame({
            "FileName": ["test_video1", "test_video2"],
            "EF": [55.0, 40.0],
            "ESV": [50.0, 60.0],
            "EDV": [110.0, 100.0],
            "FrameHeight": [112, 112],
            "FrameWidth": [112, 112],
            "FPS": [50, 50],
            "NumberOfFrames": [100, 100],
            "Split": ["TRAIN", "VAL"]
        })
        df.to_csv(self.test_csv_path, index=False)
    
    def tearDown(self):
        """Clean up test fixtures"""
        shutil.rmtree(self.temp_dir)
    
    def test_config(self):
        """Test Config dataclass"""
        config = Config(project_root=self.temp_dir)
        config.__post_init__()
        
        self.assertEqual(config.model_key, "qwen2-vl-2b")
        self.assertEqual(config.mode, "vision")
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
    
    def test_get_ef_category(self):
        """Test EF category classification"""
        self.assertIn("Normal", get_ef_category(55.0))
        self.assertIn("reduced", get_ef_category(35.0))
        self.assertIn("reduced", get_ef_category(45.0))
        self.assertIn("Hyperdynamic", get_ef_category(75.0))
    
    def test_compute_regression_metrics(self):
        """Test regression metrics computation"""
        y_true = [50.0, 55.0, 60.0, 45.0]
        y_pred = [52.0, 54.0, 58.0, 46.0]
        metrics = compute_regression_metrics(y_true, y_pred)
        self.assertIn("mae", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("r2", metrics)
        self.assertIn("pearson_r", metrics)
        self.assertIn("spearman_r", metrics)
        self.assertGreater(metrics["r2"], 0.0)
    
    def test_setup_logging(self):
        """Test logging setup"""
        log_dir = os.path.join(self.temp_dir, "logs")
        logger = setup_logging(log_dir, "test")
        self.assertIsNotNone(logger)
        self.assertTrue(os.path.exists(log_dir))


def test_all_functions():
    """Run all tests"""
    print("="*60)
    print("RUNNING VIDEO SFT TESTS")
    print("="*60)
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestVideoSFT)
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
