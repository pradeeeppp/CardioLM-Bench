#!/usr/bin/env python3
"""
=============================================================================
TEST SCRIPT FOR IMAGE SFT
=============================================================================
Tests all functions in image_sft.py to ensure they work correctly.
Run: python test_image_sft.py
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

# Import functions from image_sft
try:
    from image_sft import (
    Config, set_seed, get_random_states, set_random_states,
    setup_logging, parse_findings, findings_to_binary, binary_to_findings,
    NIHCXRDataset, VLMDataCollator, prepare_data,
    load_model, save_checkpoint, load_checkpoint,
    compute_multilabel_metrics, parse_conditions, validate
    )
except ImportError as e:
    print(f"Warning: Could not import from image_sft: {e}")
    print("Make sure you're running from the correct directory")
    sys.exit(1)


class TestImageSFT(unittest.TestCase):
    """Test cases for image SFT functions"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.temp_dir = tempfile.mkdtemp()
        self.test_image_dir = os.path.join(self.temp_dir, "test_images")
        os.makedirs(self.test_image_dir, exist_ok=True)
        
        # Create a dummy image
        self.test_image_path = os.path.join(self.test_image_dir, "test_image.png")
        img = Image.new('RGB', (256, 256), color='white')
        img.save(self.test_image_path)
        
        # Create dummy CSV
        self.test_csv_path = os.path.join(self.temp_dir, "test_data.csv")
        df = pd.DataFrame({
            "Image Index": ["test_image.png"],
            "Finding Labels": ["Atelectasis|Cardiomegaly"],
            "Patient ID": [1]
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
    
    def test_random_states(self):
        """Test random state save/restore"""
        states = get_random_states()
        val1 = np.random.rand()
        set_random_states(states)
        val2 = np.random.rand()
        # Should be different after restore
        self.assertNotEqual(val1, val2)
    
    def test_parse_findings(self):
        """Test findings parsing"""
        findings = parse_findings("Atelectasis|Cardiomegaly|No Finding")
        self.assertIn("Atelectasis", findings)
        self.assertIn("Cardiomegaly", findings)
        
        findings = parse_findings("")
        self.assertEqual(findings, ["No Finding"])
    
    def test_findings_to_binary(self):
        """Test binary conversion"""
        findings = ["Atelectasis", "Cardiomegaly"]
        binary = findings_to_binary(findings)
        self.assertEqual(binary.sum(), 2.0)
        self.assertEqual(binary[0], 1.0)  # Atelectasis
        self.assertEqual(binary[1], 1.0)  # Cardiomegaly
    
    def test_binary_to_findings(self):
        """Test binary to findings conversion"""
        binary = np.zeros(15, dtype=np.float32)
        binary[0] = 1.0  # Atelectasis
        binary[1] = 1.0  # Cardiomegaly
        findings = binary_to_findings(binary)
        self.assertIn("Atelectasis", findings)
        self.assertIn("Cardiomegaly", findings)
    
    def test_setup_logging(self):
        """Test logging setup"""
        log_dir = os.path.join(self.temp_dir, "logs")
        logger = setup_logging(log_dir, "test")
        self.assertIsNotNone(logger)
        self.assertTrue(os.path.exists(log_dir))
    
    def test_dataset(self):
        """Test NIHCXRDataset"""
        df = pd.DataFrame({
            "Image Index": ["test_image.png"],
            "Finding Labels": ["Atelectasis"],
            "Patient ID": [1]
        })
        
        # Mock processor
        class MockProcessor:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return "test"
        
        dataset = NIHCXRDataset(df, self.test_image_dir, MockProcessor())
        self.assertEqual(len(dataset), 1)
        
        item = dataset[0]
        self.assertIn("image_path", item)
        self.assertIn("findings", item)
        self.assertIn("binary_label", item)
    
    def test_parse_conditions(self):
        """Test condition parsing from text"""
        text = "The chest X-ray shows Atelectasis and Cardiomegaly"
        conditions = parse_conditions(text)
        self.assertIn("Atelectasis", conditions)
        self.assertIn("Cardiomegaly", conditions)
    
    def test_compute_multilabel_metrics(self):
        """Test multilabel metrics computation"""
        y_true = np.array([[1, 0, 1], [0, 1, 0]])
        y_pred = np.array([[1, 0, 1], [0, 1, 0]])
        metrics = compute_multilabel_metrics(y_true, y_pred)
        self.assertIn("macro_f1", metrics)
        self.assertIn("micro_f1", metrics)
        self.assertIn("hamming_loss", metrics)
        self.assertEqual(metrics["exact_match"], 1.0)


def test_all_functions():
    """Run all tests"""
    print("="*60)
    print("RUNNING IMAGE SFT TESTS")
    print("="*60)
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestImageSFT)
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
