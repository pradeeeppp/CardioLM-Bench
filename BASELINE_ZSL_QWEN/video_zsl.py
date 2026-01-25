#!/usr/bin/env python3
"""
=============================================================================
VIDEO ZSL - EchoNet Ejection Fraction Zero-Shot Prediction (COMPLETE SINGLE FILE)
=============================================================================
Zero-shot evaluation for video-based regression without fine-tuning.
- All configs, data loading, inference, metrics in ONE file
- Vision and text-only modes
- Frame extraction

Usage:
    # Vision model
    python video_zsl.py --data /path/to/FileList.csv --video-dir /path/to/Videos
    
    # Text-only model
    python video_zsl.py --data /path/to/FileList.csv --mode text --model qwen2.5-3b
    
    # Evaluate all models
    python video_zsl.py --data /path/to/FileList.csv --all-models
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
from scipy.stats import pearsonr, spearmanr

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

VISION_MODELS = {
    "qwen2-vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2-vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
}

TEXT_MODELS = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
}

EF_CATEGORIES = {
    "severely_reduced": (0, 30, "Severely reduced (<30%)"),
    "moderately_reduced": (30, 40, "Moderately reduced (30-40%)"),
    "mildly_reduced": (40, 50, "Mildly reduced (40-50%)"),
    "normal": (50, 70, "Normal (50-70%)"),
    "hyperdynamic": (70, 100, "Hyperdynamic (>70%)"),
}

@dataclass
class Config:
    model_key: str = "qwen2-vl-2b"
    mode: str = "vision"
    use_4bit: bool = True
    max_samples: int = 200
    num_frames: int = 4
    frame_size: int = 224
    seed: int = 42
    output_dir: str = "./outputs/video_zsl"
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
        if self.mode == "vision":
            return VISION_MODELS.get(self.model_key, self.model_key)
        return TEXT_MODELS.get(self.model_key, self.model_key)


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


def get_ef_category(ef: float) -> str:
    """Get clinical category"""
    for cat, (low, high, desc) in EF_CATEGORIES.items():
        if low <= ef < high:
            return desc
    return "Normal"


# =============================================================================
# FRAME EXTRACTION
# =============================================================================

def extract_frames(video_path: str, num_frames: int = 4) -> List[np.ndarray]:
    """Extract frames from video"""
    try:
        import cv2
    except ImportError:
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(num_frames)]
    
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total <= 0:
        cap.release()
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(num_frames)]
    
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        else:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
    
    cap.release()
    return frames


# =============================================================================
# DATA PROCESSING
# =============================================================================

def prepare_data(data_path: str, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Load and prepare data"""
    df = pd.read_csv(data_path)
    
    if "EF" in df.columns:
        df = df.dropna(subset=["EF"])
    
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    
    return df


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(config: Config):
    """Load model"""
    
    print(f"Loading: {config.model_name} (mode: {config.mode})")
    
    bnb_config = None
    if config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    
    if config.mode == "vision":
        processor = AutoProcessor.from_pretrained(config.model_name, trust_remote_code=True)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            config.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        processor = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        if processor.pad_token is None:
            processor.pad_token = processor.eos_token
        model = AutoModelForCausalLM.from_pretrained(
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

VISION_QUESTION = """This is a frame from an echocardiogram video showing the heart.
Analyze the left ventricle and estimate the ejection fraction (EF) as a percentage.

The ejection fraction is the percentage of blood pumped out with each heartbeat.
- Normal EF: 50-70%
- Mildly reduced: 40-50%
- Moderately reduced: 30-40%
- Severely reduced: <30%

Provide your estimate as a single number (just the percentage, e.g., "55")."""

TEXT_QUESTION = """You are a cardiologist analyzing echocardiogram data.

Study Information:
{study_info}

Based on this echocardiogram data, estimate the left ventricular ejection fraction (EF) as a percentage.

Provide your estimate as a single number (just the percentage, e.g., "55")."""


def parse_ef(text: str) -> float:
    """Parse EF value from text"""
    # Look for percentage patterns
    patterns = [
        r'(\d+\.?\d*)\s*%',
        r'(?:EF|ejection fraction)[:\s]*(\d+\.?\d*)',
        r'(\d+\.?\d*)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = float(match.group(1))
            if 0 <= value <= 100:
                return value
    
    return 55.0  # Default


def run_vision_inference(model, processor, df: pd.DataFrame, video_dir: str, config: Config) -> Dict[str, Any]:
    """Vision model inference"""
    
    y_true = []
    y_pred = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Inference"):
        ef = float(row["EF"])
        video_name = row.get("FileName", f"{idx}.avi")
        video_path = os.path.join(video_dir, video_name)
        
        if not os.path.exists(video_path):
            continue
        
        try:
            frames = extract_frames(video_path, config.num_frames)
            image = Image.fromarray(frames[0]).resize((config.frame_size, config.frame_size))
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": VISION_QUESTION}
                ]}
            ]
            
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(config.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.eos_token_id,
                )
            
            generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
            generated_text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            pred_ef = parse_ef(generated_text)
            
            y_true.append(ef)
            y_pred.append(pred_ef)
            
            image.close()
            
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    return {"y_true": y_true, "y_pred": y_pred}


def run_text_inference(model, tokenizer, df: pd.DataFrame, config: Config) -> Dict[str, Any]:
    """Text model inference"""
    
    y_true = []
    y_pred = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Inference"):
        ef = float(row["EF"])
        
        # Create study info
        study_info = []
        if "ESV" in row and not pd.isna(row["ESV"]):
            study_info.append(f"End-systolic volume: {row['ESV']:.1f} mL")
        if "EDV" in row and not pd.isna(row["EDV"]):
            study_info.append(f"End-diastolic volume: {row['EDV']:.1f} mL")
        if "FrameHeight" in row:
            study_info.append(f"Frame: {row.get('FrameHeight', 0)}x{row.get('FrameWidth', 0)}")
        
        study_text = "\n".join(study_info) if study_info else "Standard echocardiogram study"
        
        messages = [
            {"role": "user", "content": TEXT_QUESTION.format(study_info=study_text)}
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(config.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        pred_ef = parse_ef(generated_text)
        
        y_true.append(ef)
        y_pred.append(pred_ef)
    
    return {"y_true": y_true, "y_pred": y_pred}


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
    """Compute regression metrics"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    pearson_r = pearsonr(y_true, y_pred)[0] if len(y_true) > 2 else 0
    spearman_r = spearmanr(y_true, y_pred)[0] if len(y_true) > 2 else 0
    
    within_5 = np.mean(np.abs(y_true - y_pred) <= 5) * 100
    within_10 = np.mean(np.abs(y_true - y_pred) <= 10) * 100
    
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
        "within_5_pct": within_5,
        "within_10_pct": within_10,
    }


def print_results(metrics: Dict[str, float], model_name: str, logger: logging.Logger):
    """Print formatted results"""
    
    logger.info("="*60)
    logger.info(f"ZERO-SHOT RESULTS: {model_name}")
    logger.info("="*60)
    logger.info("\nRegression Metrics:")
    logger.info(f"  MAE (Mean Absolute Error):     {metrics['mae']:.2f}%")
    logger.info(f"  RMSE (Root Mean Squared Error): {metrics['rmse']:.2f}%")
    logger.info(f"  R² (Coefficient of Determination): {metrics['r2']:.4f}")
    logger.info(f"  Pearson r (Linear Correlation):  {metrics['pearson_r']:.4f}")
    logger.info(f"  Spearman ρ (Rank Correlation):   {metrics['spearman_r']:.4f}")
    logger.info("\nAccuracy Thresholds:")
    logger.info(f"  Within ±5%:  {metrics['within_5_pct']:.1f}%")
    logger.info(f"  Within ±10%: {metrics['within_10_pct']:.1f}%")
    logger.info("="*60)


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Video Zero-Shot for EchoNet EF")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--video-dir", type=str, default="")
    parser.add_argument("--model", type=str, default="qwen2-vl-2b")
    parser.add_argument("--mode", type=str, default="vision", choices=["vision", "text"])
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--output-dir", type=str, default="./outputs/video_zsl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def evaluate_model(model_key: str, df: pd.DataFrame, video_dir: str, config: Config, logger: logging.Logger) -> Dict[str, Any]:
    """Evaluate a single model"""
    
    config.model_key = model_key
    
    # Determine mode
    if model_key in TEXT_MODELS:
        config.mode = "text"
    else:
        config.mode = "vision"
    
    logger.info(f"\nEvaluating: {model_key} (mode: {config.mode})")
    
    try:
        model, processor = load_model(config)
        
        if config.mode == "vision":
            results = run_vision_inference(model, processor, df, video_dir, config)
        else:
            results = run_text_inference(model, processor, df, config)
        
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
        mode=args.mode,
        use_4bit=not args.no_4bit,
        max_samples=args.max_samples,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    config.__post_init__()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logging(config.logs_dir, f"video_zsl_{timestamp}")
    
    logger.info("="*60)
    logger.info("VIDEO ZERO-SHOT - ECHONET EF PREDICTION")
    logger.info("="*60)
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    logger.info(f"Loading data: {args.data}")
    df = prepare_data(args.data, args.max_samples)
    logger.info(f"Samples: {len(df)}")
    
    # Evaluate
    if args.all_models:
        all_models = {**VISION_MODELS, **TEXT_MODELS}
        all_results = {}
        
        for model_key in all_models.keys():
            results = evaluate_model(model_key, df, args.video_dir, config, logger)
            all_results[model_key] = results
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("SUMMARY - ALL MODELS")
        logger.info("="*60)
        logger.info(f"{'Model':<20} {'MAE (%)':<12} {'RMSE (%)':<12} {'R²':<12} {'Pearson r':<12} {'Within ±5%':<12}")
        logger.info("-"*80)
        for model_key, result in all_results.items():
            if result["status"] == "success":
                m = result["metrics"]
                logger.info(f"{model_key:<20} {m['mae']:<12.2f} {m['rmse']:<12.2f} {m['r2']:<12.4f} {m['pearson_r']:<12.4f} {m['within_5_pct']:<12.1f}")
            else:
                logger.info(f"{model_key:<20} ERROR: {result.get('error', 'Unknown')}")
        
        results_path = os.path.join(config.results_dir, "all_results.json")
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"\nAll results saved to: {results_path}")
    
    else:
        results = evaluate_model(args.model, df, args.video_dir, config, logger)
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
