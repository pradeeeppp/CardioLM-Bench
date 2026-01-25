#!/usr/bin/env python3
"""
Extract and compare GPU metrics from JSON files in ZSL results directories
"""
import os
import json
from pathlib import Path
from typing import Dict, Optional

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
    """Extract metrics from image ZSL results"""
    all_results_path = os.path.join(results_dir, "all_results.json")
    if os.path.exists(all_results_path):
        data = load_json_file(all_results_path)
        if data:
            best_metrics = {}
            best_f1 = 0
            best_model = None
            for model_key, result in data.items():
                if result.get("status") == "success" and "metrics" in result:
                    m = result["metrics"]
                    if m.get("macro_f1", 0) > best_f1:
                        best_f1 = m.get("macro_f1", 0)
                        best_metrics = m
                        best_model = model_key
            if best_model:
                best_metrics["best_model"] = best_model
            return best_metrics
    
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            data = load_json_file(os.path.join(results_dir, file))
            if data and data.get("status") == "success":
                return data.get("metrics", {})
    
    return {}

def extract_text_metrics(results_dir: str) -> Dict:
    """Extract metrics from text ZSL results"""
    all_results_path = os.path.join(results_dir, "all_results.json")
    if os.path.exists(all_results_path):
        data = load_json_file(all_results_path)
        if data:
            best_metrics = {}
            best_f1 = 0
            best_model = None
            for model_key, result in data.items():
                if result.get("status") == "success" and "metrics" in result:
                    m = result["metrics"]
                    if m.get("f1", 0) > best_f1:
                        best_f1 = m.get("f1", 0)
                        best_metrics = m
                        best_model = model_key
            if best_model:
                best_metrics["best_model"] = best_model
            return best_metrics
    
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            data = load_json_file(os.path.join(results_dir, file))
            if data and data.get("status") == "success":
                return data.get("metrics", {})
    
    return {}

def extract_video_metrics(results_dir: str) -> Dict:
    """Extract metrics from video ZSL results"""
    all_results_path = os.path.join(results_dir, "all_results.json")
    if os.path.exists(all_results_path):
        data = load_json_file(all_results_path)
        if data:
            best_metrics = {}
            best_mae = float('inf')
            best_model = None
            for model_key, result in data.items():
                if result.get("status") == "success" and "metrics" in result:
                    m = result["metrics"]
                    if m.get("mae", float('inf')) < best_mae:
                        best_mae = m.get("mae", float('inf'))
                        best_metrics = m
                        best_model = model_key
            if best_model:
                best_metrics["best_model"] = best_model
            return best_metrics
    
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            data = load_json_file(os.path.join(results_dir, file))
            if data and data.get("status") == "success":
                return data.get("metrics", {})
    
    return {}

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
    print("ZSL METRICS COMPARISON TABLE")
    print("="*80)
    
    # Image ZSL Metrics
    print("\n### IMAGE ZSL (Multi-label Classification)")
    print(f"{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    if image_metrics:
        for key in sorted(image_metrics.keys()):
            if key != "best_model":
                print(f"{key:<30} {format_metric(image_metrics[key]):<15}")
        if "best_model" in image_metrics:
            print(f"{'Best Model':<30} {image_metrics['best_model']:<15}")
    else:
        print("  No metrics found")
    
    # Text ZSL Metrics
    print("\n### TEXT ZSL (Binary Classification)")
    print(f"{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    if text_metrics:
        for key in sorted(text_metrics.keys()):
            if key != "best_model":
                print(f"{key:<30} {format_metric(text_metrics[key]):<15}")
        if "best_model" in text_metrics:
            print(f"{'Best Model':<30} {text_metrics['best_model']:<15}")
    else:
        print("  No metrics found")
    
    # Video ZSL Metrics
    print("\n### VIDEO ZSL (Regression)")
    print(f"{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    if video_metrics:
        for key in sorted(video_metrics.keys()):
            if key != "best_model":
                print(f"{key:<30} {format_metric(video_metrics[key]):<15}")
        if "best_model" in video_metrics:
            print(f"{'Best Model':<30} {video_metrics['best_model']:<15}")
    else:
        print("  No metrics found")
    
    # Combined comparison
    print("\n" + "="*80)
    print("COMBINED METRICS COMPARISON")
    print("="*80)
    print(f"{'Task':<20} {'Primary Metric':<30} {'Value':<15}")
    print("-" * 65)
    
    img_primary = image_metrics.get("macro_f1", "N/A")
    text_primary = text_metrics.get("f1", "N/A")
    video_primary = video_metrics.get("mae", "N/A")
    
    print(f"{'Image ZSL':<20} {'macro_f1':<30} {format_metric(img_primary):<15}")
    print(f"{'Text ZSL':<20} {'f1':<30} {format_metric(text_primary):<15}")
    print(f"{'Video ZSL':<20} {'mae':<30} {format_metric(video_primary):<15}")

def main():
    """Main function"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Define results directories
    image_results = os.path.join(base_dir, "outputs", "image_zsl", "results")
    text_results = os.path.join(base_dir, "outputs", "text_zsl", "results")
    video_results = os.path.join(base_dir, "outputs", "video_zsl", "results")
    
    print("Extracting ZSL metrics from JSON files...")
    print(f"Image ZSL results: {image_results}")
    print(f"Text ZSL results: {text_results}")
    print(f"Video ZSL results: {video_results}")
    
    # Extract metrics
    image_metrics = extract_image_metrics(image_results)
    text_metrics = extract_text_metrics(text_results)
    video_metrics = extract_video_metrics(video_results)
    
    # Print comparison
    print_comparison_table(image_metrics, text_metrics, video_metrics)
    
    # Save to JSON
    output = {
        "image_zsl": image_metrics,
        "text_zsl": text_metrics,
        "video_zsl": video_metrics
    }
    
    output_path = os.path.join(base_dir, "metrics_comparison.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Metrics saved to: {output_path}")

if __name__ == "__main__":
    main()
