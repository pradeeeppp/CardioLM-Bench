#!/usr/bin/env python3
"""
=============================================================================
IMAGE ZSL - NIH Chest X-Ray Zero-Shot Classification (COMPLETE SINGLE FILE)
=============================================================================
Zero-shot evaluation for medical image classification without fine-tuning.
- All configs, data loading, inference, metrics in ONE file
- Multiple VLM support
- Multi-label classification

Usage:
    # Evaluate single model
    python image_zsl.py --data /path/to/Data_Entry.csv --image-dir /path/to/images
    
    # Evaluate all models
    python image_zsl.py --data /path/to/Data_Entry.csv --image-dir /path/to/images --all-models
=============================================================================
"""

import os
import sys
import json
import random
import re
import argparse
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from PIL import Image

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from sklearn.metrics import f1_score, accuracy_score, hamming_loss
from qwen_vl_utils import process_vision_info

# =============================================================================
# CONFIGURATION
# =============================================================================

VISION_MODELS = {
    "qwen2-vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2-vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
}

NIH_CONDITIONS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
    "No Finding", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"
]

@dataclass
class Config:
    model_key: str = "qwen2-vl-2b"
    use_4bit: bool = True
    max_samples: int = 200
    image_size: int = 512
    seed: int = 42
    output_dir: str = "./outputs/image_zsl"
    device: str = "cuda"
    
    def __post_init__(self):
        self.datasets_dir = os.path.join(self.output_dir, "datasets")
        self.results_dir = os.path.join(self.output_dir, "results")
        self.logs_dir = os.path.join(self.output_dir, "logs")
        os.makedirs(self.datasets_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
    
    @property
    def model_name(self):
        return VISION_MODELS.get(self.model_key, self.model_key)


# =============================================================================
# UTILITIES
# =============================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: str, name: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []
    
    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)
    
    return logger


# =============================================================================
# DATA PROCESSING
# =============================================================================

def parse_findings(label_str: str) -> List[str]:
    """Parse findings from label string"""
    if pd.isna(label_str) or label_str == "":
        return ["No Finding"]
    findings = [f.strip() for f in label_str.split("|")]
    return [f for f in findings if f in NIH_CONDITIONS]


def findings_to_binary(findings: List[str]) -> np.ndarray:
    """Convert findings to binary vector"""
    binary = np.zeros(len(NIH_CONDITIONS), dtype=np.float32)
    for f in findings:
        if f in NIH_CONDITIONS:
            binary[NIH_CONDITIONS.index(f)] = 1.0
    return binary


def prepare_data(
    data_path: str,
    image_dir: str,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    """Load and prepare data"""
    df = pd.read_csv(data_path)
    
    # Filter to existing images
    if max_samples:
        df = df.head(max_samples)
    
    # Parse labels
    label_col = "Finding Labels" if "Finding Labels" in df.columns else df.columns[1]
    df["findings"] = df[label_col].apply(parse_findings)
    df["binary_label"] = df["findings"].apply(findings_to_binary)
    
    return df


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(config: Config):
    """Load VLM for inference"""
    
    print(f"Loading: {config.model_name}")
    
    bnb_config = None
    if config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    
    processor = AutoProcessor.from_pretrained(
        config.model_name,
        trust_remote_code=True,
    )
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        config.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    model.eval()
    
    return model, processor


# =============================================================================
# ZERO-SHOT INFERENCE
# =============================================================================

QUESTION = f"""Analyze this chest X-ray image and identify ALL conditions that are present from the following list:
{', '.join(NIH_CONDITIONS)}

List ONLY the conditions that you can identify in this image. If the X-ray appears normal, respond with "No Finding".
Be specific and list each condition on a separate line."""


def load_image(image_path: str, max_size: int = 512) -> Image.Image:
    """Load and resize image"""
    img = Image.open(image_path).convert("RGB")
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return img


def parse_conditions(text: str) -> List[str]:
    """Parse conditions from generated text"""
    detected = []
    text_lower = text.lower()
    
    for cond in NIH_CONDITIONS:
        cond_lower = cond.lower()
        cond_spaced = cond.replace("_", " ").lower()
        
        if cond_lower in text_lower or cond_spaced in text_lower:
            detected.append(cond)
    
    # Handle normal case
    if not detected:
        if any(w in text_lower for w in ["normal", "no finding", "no abnormal", "unremarkable"]):
            detected = ["No Finding"]
    
    return detected if detected else ["No Finding"]


def run_inference(
    model,
    processor,
    df: pd.DataFrame,
    image_dir: str,
    config: Config,
) -> Dict[str, Any]:
    """Run zero-shot inference"""
    
    all_true = []
    all_pred = []
    raw_outputs = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Inference"):
        image_name = row["Image Index"]
        image_path = os.path.join(image_dir, image_name)
        true_binary = row["binary_label"]
        
        if not os.path.exists(image_path):
            continue
        
        try:
            image = load_image(image_path, config.image_size)
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": QUESTION}
                ]}
            ]
            
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            inputs = processor(
                text=[text],
                images=[image],
                padding=True,
                return_tensors="pt",
            ).to(config.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=150,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            generated_text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # Parse conditions
            pred_conditions = parse_conditions(generated_text)
            pred_binary = findings_to_binary(pred_conditions)
            
            all_true.append(true_binary)
            all_pred.append(pred_binary)
            raw_outputs.append(generated_text)
            
            image.close()
            
        except Exception as e:
            print(f"Error processing {image_name}: {e}")
            continue
    
    return {
        "y_true": np.array(all_true),
        "y_pred": np.array(all_pred),
        "raw_outputs": raw_outputs,
    }


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute multi-label metrics"""
    
    metrics = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "exact_match": accuracy_score(y_true, y_pred),
    }
    
    # Per-class F1
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, cond in enumerate(NIH_CONDITIONS):
        metrics[f"f1_{cond}"] = per_class_f1[i]
    
    return metrics


def print_results(metrics: Dict[str, float], model_name: str, logger: logging.Logger):
    """Print formatted results"""
    
    logger.info("="*60)
    logger.info(f"ZERO-SHOT RESULTS: {model_name}")
    logger.info("="*60)
    logger.info("\nOverall Metrics:")
    logger.info(f"  Macro F1:     {metrics['macro_f1']:.4f}")
    logger.info(f"  Micro F1:     {metrics['micro_f1']:.4f}")
    logger.info(f"  Hamming Loss: {metrics['hamming_loss']:.4f} (lower is better)")
    logger.info(f"  Exact Match:  {metrics['exact_match']:.4f} ({metrics['exact_match']*100:.1f}%)")
    logger.info("\nPer-class F1 Scores:")
    for cond in NIH_CONDITIONS:
        f1 = metrics.get(f"f1_{cond}", 0)
        logger.info(f"  {cond:<20}: {f1:.4f}")
    logger.info("="*60)


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Image Zero-Shot for NIH CXR")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="qwen2-vl-2b", choices=list(VISION_MODELS.keys()))
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--output-dir", type=str, default="./outputs/image_zsl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def evaluate_model(model_key: str, df: pd.DataFrame, image_dir: str, config: Config, logger: logging.Logger) -> Dict[str, Any]:
    """Evaluate a single model"""
    
    config.model_key = model_key
    
    logger.info(f"\nEvaluating: {model_key}")
    
    try:
        model, processor = load_model(config)
        results = run_inference(model, processor, df, image_dir, config)
        metrics = compute_metrics(results["y_true"], results["y_pred"])
        print_results(metrics, model_key, logger)
        
        del model, processor
        torch.cuda.empty_cache()
        
        return {"status": "success", "metrics": metrics}
    
    except Exception as e:
        logger.info(f"ERROR: {e}")
        return {"status": "error", "error": str(e)}


def main():
    args = parse_args()
    
    set_seed(args.seed)
    
    config = Config(
        use_4bit=not args.no_4bit,
        max_samples=args.max_samples,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    config.__post_init__()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logging(config.logs_dir, f"image_zsl_{timestamp}")
    
    logger.info("="*60)
    logger.info("IMAGE ZERO-SHOT - NIH CHEST X-RAY")
    logger.info("="*60)
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    logger.info(f"Loading data: {args.data}")
    df = prepare_data(args.data, args.image_dir, args.max_samples)
    logger.info(f"Samples: {len(df)}")
    
    # Evaluate
    if args.all_models:
        all_results = {}
        for model_key in VISION_MODELS.keys():
            results = evaluate_model(model_key, df, args.image_dir, config, logger)
            all_results[model_key] = results
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("SUMMARY - ALL MODELS")
        logger.info("="*60)
        logger.info(f"{'Model':<20} {'Macro F1':<12} {'Micro F1':<12} {'Hamming Loss':<15} {'Exact Match':<12}")
        logger.info("-"*70)
        for model_key, result in all_results.items():
            if result["status"] == "success":
                m = result["metrics"]
                logger.info(f"{model_key:<20} {m['macro_f1']:<12.4f} {m['micro_f1']:<12.4f} {m['hamming_loss']:<15.4f} {m['exact_match']:<12.4f}")
            else:
                logger.info(f"{model_key:<20} ERROR: {result.get('error', 'Unknown')}")
        
        results_path = os.path.join(config.results_dir, "all_results.json")
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"\nAll results saved to: {results_path}")
    
    else:
        results = evaluate_model(args.model, df, args.image_dir, config, logger)
        results_path = os.path.join(config.results_dir, f"{args.model}_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"\nResults saved to: {results_path}")
    
    logger.info("\n" + "="*60)
    logger.info("FILE LOCATIONS")
    logger.info("="*60)
    logger.info(f"Results directory: {config.results_dir}")
    logger.info(f"Logs directory: {config.logs_dir}")
    logger.info(f"Datasets directory: {config.datasets_dir}")


if __name__ == "__main__":
    main()
