#!/usr/bin/env python3
"""
Extract and compare GPU metrics from JSON files in results directories
"""
import os
import json
import glob
from pathlib import Path
from typing import Dict, List, Optional

def load_json_file(filepath: str) -> Optional[Dict]:
    """Load JSON file if it exists"""
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    return None

def extract_image_metrics(results_dir: str) -> Dict:
    """Extract metrics from image SFT results"""
    json_path = os.path.join(results_dir, "results.json")
    data = load_json_file(json_path)
    
    if not data:
        return {}
    
    metrics = {}
    if "best_metric" in data:
        metrics["best_metric"] = data["best_metric"]
    
    # Check checkpoint directories for detailed metrics
    checkpoint_dir = os.path.join(os.path.dirname(results_dir), "checkpoints")
    best_checkpoint = os.path.join(checkpoint_dir, "best", "metrics.json")
    best_data = load_json_file(best_checkpoint)
    
    if best_data:
        for key, value in best_data.items():
            if key.startswith("val_"):
                metrics[key] = value
    
    return metrics

def extract_text_metrics(results_dir: str) -> Dict:
    """Extract metrics from text SFT results"""
    json_path = os.path.join(results_dir, "final_results.json")
    data = load_json_file(json_path)
    
    if not data:
        return {}
    
    metrics = {}
    if "best_metric" in data:
        metrics["best_metric"] = data["best_metric"]
    
    if "test_metrics" in data:
        for key, value in data["test_metrics"].items():
            metrics[f"test_{key}"] = value
    
    # Check checkpoint directories
    checkpoint_dir = os.path.join(os.path.dirname(results_dir), "checkpoints")
    best_checkpoint = os.path.join(checkpoint_dir, "best", "metrics.json")
    best_data = load_json_file(best_checkpoint)
    
    if best_data:
        for key, value in best_data.items():
            if key.startswith("val_"):
                metrics[key] = value
    
    return metrics

def extract_video_metrics(results_dir: str) -> Dict:
    """Extract metrics from video SFT results"""
    json_path = os.path.join(results_dir, "results.json")
    data = load_json_file(json_path)
    
    if not data:
        return {}
    
    metrics = {}
    if "best_mae" in data:
        metrics["best_mae"] = data["best_mae"]
    
    # Check checkpoint directories
    checkpoint_dir = os.path.join(os.path.dirname(results_dir), "checkpoints")
    best_checkpoint = os.path.join(checkpoint_dir, "best", "metrics.json")
    best_data = load_json_file(best_checkpoint)
    
    if best_data:
        for key, value in best_data.items():
            if key.startswith("val_"):
                metrics[key] = value
    
    return metrics

def format_metric(value, precision=4):
    """Format metric value for display"""
    if value is None:
        return "N/A"
    if isinstance(value, (int, float)):
        return f"{value:.{precision}f}"
    return str(value)

def print_comparison_table(image_metrics: Dict, text_metrics: Dict, video_metrics: Dict):
    """Print comparison table"""
    print("\n" + "="*80)
    print("METRICS COMPARISON TABLE")
    print("="*80)
    
    # Image SFT Metrics
    print("\n### IMAGE SFT (Multi-label Classification)")
    print(f"{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    for key in sorted(image_metrics.keys()):
        print(f"{key:<30} {format_metric(image_metrics[key]):<15}")
    
    # Text SFT Metrics
    print("\n### TEXT SFT (Binary Classification)")
    print(f"{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    for key in sorted(text_metrics.keys()):
        print(f"{key:<30} {format_metric(text_metrics[key]):<15}")
    
    # Video SFT Metrics
    print("\n### VIDEO SFT (Regression)")
    print(f"{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    for key in sorted(video_metrics.keys()):
        print(f"{key:<30} {format_metric(video_metrics[key]):<15}")
    
    # Combined comparison
    print("\n" + "="*80)
    print("COMBINED METRICS COMPARISON")
    print("="*80)
    print(f"{'Task':<20} {'Primary Metric':<30} {'Value':<15}")
    print("-" * 65)
    
    img_primary = image_metrics.get("val_macro_f1", image_metrics.get("best_metric", "N/A"))
    text_primary = text_metrics.get("val_f1", text_metrics.get("best_metric", "N/A"))
    video_primary = video_metrics.get("val_mae", video_metrics.get("best_mae", "N/A"))
    
    print(f"{'Image SFT':<20} {'val_macro_f1':<30} {format_metric(img_primary):<15}")
    print(f"{'Text SFT':<20} {'val_f1':<30} {format_metric(text_primary):<15}")
    print(f"{'Video SFT':<20} {'val_mae':<30} {format_metric(video_primary):<15}")

def extract_zsl_image_metrics(results_dir: str) -> Dict:
    """Extract metrics from image ZSL results"""
    # Check for all_results.json or model-specific results
    all_results_path = os.path.join(results_dir, "all_results.json")
    if os.path.exists(all_results_path):
        data = load_json_file(all_results_path)
        if data:
            # Extract best model metrics
            best_metrics = {}
            best_f1 = 0
            for model_key, result in data.items():
                if result.get("status") == "success" and "metrics" in result:
                    m = result["metrics"]
                    if m.get("macro_f1", 0) > best_f1:
                        best_f1 = m.get("macro_f1", 0)
                        best_metrics = m
            return best_metrics
    
    # Check for individual model results
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            data = load_json_file(os.path.join(results_dir, file))
            if data and data.get("status") == "success":
                return data.get("metrics", {})
    
    return {}

def extract_zsl_text_metrics(results_dir: str) -> Dict:
    """Extract metrics from text ZSL results"""
    all_results_path = os.path.join(results_dir, "all_results.json")
    if os.path.exists(all_results_path):
        data = load_json_file(all_results_path)
        if data:
            best_metrics = {}
            best_f1 = 0
            for model_key, result in data.items():
                if result.get("status") == "success" and "metrics" in result:
                    m = result["metrics"]
                    if m.get("f1", 0) > best_f1:
                        best_f1 = m.get("f1", 0)
                        best_metrics = m
            return best_metrics
    
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            data = load_json_file(os.path.join(results_dir, file))
            if data and data.get("status") == "success":
                return data.get("metrics", {})
    
    return {}

def extract_zsl_video_metrics(results_dir: str) -> Dict:
    """Extract metrics from video ZSL results"""
    all_results_path = os.path.join(results_dir, "all_results.json")
    if os.path.exists(all_results_path):
        data = load_json_file(all_results_path)
        if data:
            best_metrics = {}
            best_mae = float('inf')
            for model_key, result in data.items():
                if result.get("status") == "success" and "metrics" in result:
                    m = result["metrics"]
                    if m.get("mae", float('inf')) < best_mae:
                        best_mae = m.get("mae", float('inf'))
                        best_metrics = m
            return best_metrics
    
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            data = load_json_file(os.path.join(results_dir, file))
            if data and data.get("status") == "success":
                return data.get("metrics", {})
    
    return {}

def main():
    """Main function"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # SFT results directories
    sft_image_results = os.path.join(base_dir, "outputs", "image_sft", "results")
    sft_text_results = os.path.join(base_dir, "outputs", "text_sft", "results")
    sft_video_results = os.path.join(base_dir, "outputs", "video_sft", "results")
    
    # ZSL results directories
    zsl_base = os.path.join(os.path.dirname(base_dir), "BASELINE_ZSL_QWEN")
    zsl_image_results = os.path.join(zsl_base, "outputs", "image_zsl", "results")
    zsl_text_results = os.path.join(zsl_base, "outputs", "text_zsl", "results")
    zsl_video_results = os.path.join(zsl_base, "outputs", "video_zsl", "results")
    
    print("="*80)
    print("EXTRACTING METRICS FROM JSON FILES")
    print("="*80)
    
    # Extract SFT metrics
    print("\nSFT Results:")
    print(f"  Image SFT: {sft_image_results}")
    print(f"  Text SFT:  {sft_text_results}")
    print(f"  Video SFT: {sft_video_results}")
    
    sft_image_metrics = extract_image_metrics(sft_image_results)
    sft_text_metrics = extract_text_metrics(sft_text_results)
    sft_video_metrics = extract_video_metrics(sft_video_results)
    
    # Extract ZSL metrics
    print("\nZSL Results:")
    print(f"  Image ZSL: {zsl_image_results}")
    print(f"  Text ZSL:  {zsl_text_results}")
    print(f"  Video ZSL: {zsl_video_results}")
    
    zsl_image_metrics = extract_zsl_image_metrics(zsl_image_results)
    zsl_text_metrics = extract_zsl_text_metrics(zsl_text_results)
    zsl_video_metrics = extract_zsl_video_metrics(zsl_video_results)
    
    # Print SFT comparison
    print("\n" + "="*80)
    print("SFT METRICS COMPARISON")
    print("="*80)
    print_comparison_table(sft_image_metrics, sft_text_metrics, sft_video_metrics)
    
    # Print ZSL comparison
    if any([zsl_image_metrics, zsl_text_metrics, zsl_video_metrics]):
        print("\n" + "="*80)
        print("ZSL METRICS COMPARISON")
        print("="*80)
        print_comparison_table(zsl_image_metrics, zsl_text_metrics, zsl_video_metrics)
    
    # Save to JSON
    output = {
        "sft": {
            "image_sft": sft_image_metrics,
            "text_sft": sft_text_metrics,
            "video_sft": sft_video_metrics
        },
        "zsl": {
            "image_zsl": zsl_image_metrics,
            "text_zsl": zsl_text_metrics,
            "video_zsl": zsl_video_metrics
        }
    }
    
    output_path = os.path.join(base_dir, "metrics_comparison.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ All metrics saved to: {output_path}")

if __name__ == "__main__":
    main()
