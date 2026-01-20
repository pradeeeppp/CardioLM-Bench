#!/usr/bin/env python3
"""
=============================================================================
DATA LOADING TEST SCRIPT
=============================================================================
Test that all datasets can be loaded and processed correctly.
Run this to verify your data paths are correct before HPC submission.

Usage:
    python test_data_loading.py --framingham /path/to/framingham.csv
    python test_data_loading.py --nih /path/to/Data_Entry.csv --nih-images /path/to/images
    python test_data_loading.py --echonet /path/to/FileList.csv --echonet-videos /path/to/Videos
=============================================================================
"""

import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path


def test_framingham(data_path: str):
    """Test Framingham dataset loading"""
    print("\n" + "="*50)
    print("TESTING: Framingham Dataset")
    print("="*50)
    
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Loaded CSV: {len(df)} rows, {len(df.columns)} columns")
        
        # Check required columns
        required = ['age', 'male', 'sysBP', 'diaBP', 'BMI', 'TenYearCHD']
        missing = [c for c in required if c not in df.columns]
        if missing:
            print(f"✗ Missing columns: {missing}")
            return False
        print(f"✓ Required columns present")
        
        # Check target
        target_dist = df['TenYearCHD'].value_counts()
        print(f"✓ Target distribution:\n{target_dist}")
        
        # Check for missing values
        missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        print(f"✓ Missing values: {missing_pct:.2f}%")
        
        print("\n✅ Framingham dataset OK!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_nih(data_path: str, image_dir: str):
    """Test NIH Chest X-Ray dataset loading"""
    print("\n" + "="*50)
    print("TESTING: NIH Chest X-Ray Dataset")
    print("="*50)
    
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Loaded CSV: {len(df)} rows")
        
        # Check columns
        if 'Image Index' not in df.columns:
            print("✗ Missing 'Image Index' column")
            return False
        print("✓ Image Index column present")
        
        # Check image directory
        if not os.path.exists(image_dir):
            print(f"✗ Image directory not found: {image_dir}")
            return False
        print(f"✓ Image directory exists")
        
        # Check sample images
        sample_images = df['Image Index'].head(10).tolist()
        found = 0
        for img in sample_images:
            if os.path.exists(os.path.join(image_dir, img)):
                found += 1
        print(f"✓ Sample images found: {found}/10")
        
        # Check labels
        label_col = 'Finding Labels' if 'Finding Labels' in df.columns else df.columns[1]
        unique_labels = set()
        for labels in df[label_col].dropna():
            for l in str(labels).split('|'):
                unique_labels.add(l.strip())
        print(f"✓ Unique conditions: {len(unique_labels)}")
        
        print("\n✅ NIH dataset OK!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_echonet(data_path: str, video_dir: str):
    """Test EchoNet dataset loading"""
    print("\n" + "="*50)
    print("TESTING: EchoNet Dataset")
    print("="*50)
    
    try:
        df = pd.read_csv(data_path)
        print(f"✓ Loaded CSV: {len(df)} rows")
        
        # Check EF column
        if 'EF' not in df.columns:
            print("✗ Missing 'EF' column")
            return False
        print("✓ EF column present")
        
        # EF statistics
        ef_stats = df['EF'].describe()
        print(f"✓ EF range: {ef_stats['min']:.1f} - {ef_stats['max']:.1f}")
        print(f"✓ EF mean: {ef_stats['mean']:.1f} ± {ef_stats['std']:.1f}")
        
        # Check video directory
        if not os.path.exists(video_dir):
            print(f"✗ Video directory not found: {video_dir}")
            return False
        print(f"✓ Video directory exists")
        
        # Check sample videos
        if 'FileName' in df.columns:
            sample_videos = df['FileName'].head(10).tolist()
            found = 0
            for vid in sample_videos:
                if os.path.exists(os.path.join(video_dir, vid)):
                    found += 1
            print(f"✓ Sample videos found: {found}/10")
        
        print("\n✅ EchoNet dataset OK!")
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Test data loading")
    parser.add_argument("--framingham", type=str, help="Path to framingham.csv")
    parser.add_argument("--nih", type=str, help="Path to NIH Data_Entry.csv")
    parser.add_argument("--nih-images", type=str, help="Path to NIH images directory")
    parser.add_argument("--echonet", type=str, help="Path to EchoNet FileList.csv")
    parser.add_argument("--echonet-videos", type=str, help="Path to EchoNet Videos directory")
    args = parser.parse_args()
    
    print("="*50)
    print("DATA LOADING TESTS")
    print("="*50)
    
    all_passed = True
    
    if args.framingham:
        if not test_framingham(args.framingham):
            all_passed = False
    
    if args.nih and args.nih_images:
        if not test_nih(args.nih, args.nih_images):
            all_passed = False
    
    if args.echonet and args.echonet_videos:
        if not test_echonet(args.echonet, args.echonet_videos):
            all_passed = False
    
    if not any([args.framingham, args.nih, args.echonet]):
        print("\nNo datasets specified. Use --help for options.")
    
    print("\n" + "="*50)
    if all_passed:
        print("✅ ALL DATA TESTS PASSED!")
    else:
        print("❌ SOME TESTS FAILED - FIX BEFORE HPC SUBMISSION")
    print("="*50)


if __name__ == "__main__":
    main()
