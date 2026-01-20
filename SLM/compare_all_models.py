#!/usr/bin/env python3
"""
=============================================================================
SLM COMPARISON SCRIPT - Compare All Small Language Models
=============================================================================
Run SFT or ZSL across all supported SLMs/VLMs and generate comparison report.

Supported Models:
- Text: Qwen2.5-3B/7B, Phi-3.5-mini, Gemma-2-2B, Llama-3.2-3B, Mistral-7B
- Vision: Qwen2-VL-2B/7B

Usage:
    python compare_all_models.py --task text-sft --data /path/to/data.csv
    python compare_all_models.py --task image-zsl --data /path/to/data.csv --image-dir /path/to/images
=============================================================================
"""

import os
import sys
import json
import argparse
import subprocess
from datetime import datetime
from pathlib import Path

# Model configurations
TEXT_MODELS = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct",
    "gemma-2-2b": "google/gemma-2-2b-it",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
}

VISION_MODELS = {
    "qwen2-vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2-vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
}


def run_text_sft(model_key: str, data_path: str, output_dir: str, epochs: int = 10):
    """Run text SFT for a single model"""
    script = "../BASELINE_SFT_QWEN/text_sft.py"
    cmd = [
        "python", script,
        "--data", data_path,
        "--model", model_key,
        "--epochs", str(epochs),
        "--output-dir", os.path.join(output_dir, model_key),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def run_text_zsl(model_key: str, data_path: str, output_dir: str, max_samples: int = 500):
    """Run text ZSL for a single model"""
    script = "../BASELINE_ZSL_QWEN/text_zsl.py"
    cmd = [
        "python", script,
        "--data", data_path,
        "--model", model_key,
        "--max-samples", str(max_samples),
        "--output-dir", os.path.join(output_dir, model_key),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def run_image_sft(model_key: str, data_path: str, image_dir: str, output_dir: str, epochs: int = 10):
    """Run image SFT for a single model"""
    script = "../BASELINE_SFT_QWEN/image_sft.py"
    cmd = [
        "python", script,
        "--data", data_path,
        "--image-dir", image_dir,
        "--model", model_key,
        "--epochs", str(epochs),
        "--output-dir", os.path.join(output_dir, model_key),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def run_image_zsl(model_key: str, data_path: str, image_dir: str, output_dir: str, max_samples: int = 200):
    """Run image ZSL for a single model"""
    script = "../BASELINE_ZSL_QWEN/image_zsl.py"
    cmd = [
        "python", script,
        "--data", data_path,
        "--image-dir", image_dir,
        "--model", model_key,
        "--max-samples", str(max_samples),
        "--output-dir", os.path.join(output_dir, model_key),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def run_video_sft(model_key: str, data_path: str, video_dir: str, output_dir: str, epochs: int = 10):
    """Run video SFT for a single model"""
    script = "../BASELINE_SFT_QWEN/video_sft.py"
    cmd = [
        "python", script,
        "--data", data_path,
        "--video-dir", video_dir,
        "--model", model_key,
        "--epochs", str(epochs),
        "--output-dir", os.path.join(output_dir, model_key),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def run_video_zsl(model_key: str, data_path: str, video_dir: str, output_dir: str, max_samples: int = 200):
    """Run video ZSL for a single model"""
    script = "../BASELINE_ZSL_QWEN/video_zsl.py"
    cmd = [
        "python", script,
        "--data", data_path,
        "--video-dir", video_dir,
        "--model", model_key,
        "--max-samples", str(max_samples),
        "--output-dir", os.path.join(output_dir, model_key),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def generate_report(results: dict, output_dir: str, task: str):
    """Generate comparison report"""
    report_path = os.path.join(output_dir, "comparison_report.md")
    
    with open(report_path, "w") as f:
        f.write(f"# SLM Comparison Report: {task}\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Results Summary\n\n")
        f.write("| Model | Status | Key Metric |\n")
        f.write("|-------|--------|------------|\n")
        
        for model, result in results.items():
            status = "✓" if result.get("success") else "✗"
            metric = result.get("metric", "N/A")
            f.write(f"| {model} | {status} | {metric} |\n")
        
        f.write("\n## Detailed Results\n\n")
        f.write("```json\n")
        f.write(json.dumps(results, indent=2, default=str))
        f.write("\n```\n")
    
    print(f"Report saved: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare all SLMs")
    parser.add_argument("--task", type=str, required=True,
                       choices=["text-sft", "text-zsl", "image-sft", "image-zsl", "video-sft", "video-zsl"])
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--image-dir", type=str, default="")
    parser.add_argument("--video-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="./outputs/comparison")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=500)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print(f"SLM COMPARISON: {args.task}")
    print("="*60)
    
    # Select models based on task
    if "text" in args.task:
        models = TEXT_MODELS
    else:
        models = VISION_MODELS
    
    results = {}
    
    for model_key in models.keys():
        print(f"\nRunning: {model_key}")
        
        try:
            if args.task == "text-sft":
                result = run_text_sft(model_key, args.data, args.output_dir, args.epochs)
            elif args.task == "text-zsl":
                result = run_text_zsl(model_key, args.data, args.output_dir, args.max_samples)
            elif args.task == "image-sft":
                result = run_image_sft(model_key, args.data, args.image_dir, args.output_dir, args.epochs)
            elif args.task == "image-zsl":
                result = run_image_zsl(model_key, args.data, args.image_dir, args.output_dir, args.max_samples)
            elif args.task == "video-sft":
                result = run_video_sft(model_key, args.data, args.video_dir, args.output_dir, args.epochs)
            elif args.task == "video-zsl":
                result = run_video_zsl(model_key, args.data, args.video_dir, args.output_dir, args.max_samples)
            
            results[model_key] = {
                "success": result.returncode == 0,
                "stdout": result.stdout[-1000:] if result.stdout else "",
                "stderr": result.stderr[-500:] if result.stderr else "",
            }
            
        except Exception as e:
            results[model_key] = {"success": False, "error": str(e)}
    
    # Generate report
    generate_report(results, args.output_dir, args.task)
    
    # Save raw results
    with open(os.path.join(args.output_dir, "raw_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
