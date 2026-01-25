#!/usr/bin/env python3
"""
=============================================================================
TEXT ZSL - Framingham CHD Zero-Shot Prediction (COMPLETE SINGLE FILE)
=============================================================================
Zero-shot evaluation for text classification without fine-tuning.
- All configs, data loading, inference, metrics in ONE file
- Multiple SLM support
- Comprehensive evaluation metrics

Usage:
    # Evaluate single model
    python text_zsl.py --data /path/to/framingham.csv --model qwen2.5-3b
    
    # Evaluate all models
    python text_zsl.py --data /path/to/framingham.csv --all-models
    
    # Limit samples for quick test
    python text_zsl.py --data /path/to/framingham.csv --max-samples 100
=============================================================================
"""

import os
import sys
import json
import random
import re
import argparse
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)

# =============================================================================
# CONFIGURATION
# =============================================================================

TEXT_MODELS = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct",
    "gemma-2-2b": "google/gemma-2-2b-it",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
}

@dataclass
class Config:
    model_key: str = "qwen2.5-3b"
    use_4bit: bool = True
    max_samples: int = 500
    seed: int = 42
    output_dir: str = "./outputs/text_zsl"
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


# =============================================================================
# DATA PROCESSING
# =============================================================================

TARGET_COL = "TenYearCHD"

def row_to_clinical_text(row: pd.Series) -> str:
    """Convert patient row to clinical narrative"""
    text_parts = []
    
    gender = "Male" if row.get("male", 0) == 1 else "Female"
    age = int(row.get("age", 0))
    text_parts.append(f"Patient: {age}-year-old {gender}")
    
    edu_map = {1: "some high school", 2: "high school graduate", 
               3: "some college", 4: "college graduate"}
    edu = edu_map.get(int(row.get("education", 1)), "unknown")
    text_parts.append(f"Education: {edu}")
    
    if row.get("currentSmoker", 0) == 1:
        cigs = int(row.get("cigsPerDay", 0))
        text_parts.append(f"Smoking: {cigs} cigarettes/day")
    else:
        text_parts.append("Smoking: Non-smoker")
    
    if row.get("BPMeds", 0) == 1:
        text_parts.append("Medications: On BP medication")
    
    conditions = []
    if row.get("prevalentStroke", 0) == 1:
        conditions.append("prior stroke")
    if row.get("prevalentHyp", 0) == 1:
        conditions.append("hypertension")
    if row.get("diabetes", 0) == 1:
        conditions.append("diabetes")
    if conditions:
        text_parts.append(f"History: {', '.join(conditions)}")
    
    text_parts.append(f"BP: {int(row.get('sysBP', 0))}/{int(row.get('diaBP', 0))} mmHg")
    text_parts.append(f"Heart Rate: {int(row.get('heartRate', 0))} bpm")
    text_parts.append(f"BMI: {row.get('BMI', 0):.1f}")
    text_parts.append(f"Total Cholesterol: {int(row.get('totChol', 0))} mg/dL")
    text_parts.append(f"Glucose: {int(row.get('glucose', 0))} mg/dL")
    
    return "\n".join(text_parts)


def prepare_data(data_path: str, max_samples: Optional[int] = None) -> pd.DataFrame:
    """Load and prepare data"""
    df = pd.read_csv(data_path)
    df = df.dropna(subset=[TARGET_COL])
    
    # Fill missing values
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].median())
    
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    
    df["text_input"] = df.apply(row_to_clinical_text, axis=1)
    
    return df


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(config: Config):
    """Load model for inference"""
    
    print(f"Loading: {config.model_name}")
    
    bnb_config = None
    if config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if not config.use_4bit else None,
    )
    
    model.eval()
    
    return model, tokenizer


# =============================================================================
# ZERO-SHOT INFERENCE
# =============================================================================

SYSTEM_PROMPT = """You are an experienced cardiologist specializing in cardiovascular risk assessment. 
Analyze patient data and predict 10-year coronary heart disease (CHD) risk."""

QUESTION_PROMPT = """Based on the following patient profile, predict if this patient will develop coronary heart disease within the next 10 years.

Patient Profile:
{patient_text}

Respond with ONLY a single digit:
- 1 if the patient is at HIGH RISK of developing CHD
- 0 if the patient is at LOW RISK of developing CHD

Your prediction:"""


def parse_prediction(text: str) -> int:
    """Parse model output to binary prediction"""
    text = text.strip()
    
    # Look for 0 or 1
    match = re.search(r'\b([01])\b', text)
    if match:
        return int(match.group(1))
    
    # Keyword matching
    text_lower = text.lower()
    positive_keywords = ["yes", "high risk", "high-risk", "positive", "will develop", "likely"]
    negative_keywords = ["no", "low risk", "low-risk", "negative", "will not", "unlikely"]
    
    for kw in positive_keywords:
        if kw in text_lower:
            return 1
    for kw in negative_keywords:
        if kw in text_lower:
            return 0
    
    return 0  # Default


def run_inference(
    model,
    tokenizer,
    df: pd.DataFrame,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run zero-shot inference"""
    
    y_true = []
    y_pred = []
    raw_outputs = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Inference"):
        patient_text = row["text_input"]
        label = int(row[TARGET_COL])
        
        # Create prompt
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": QUESTION_PROMPT.format(patient_text=patient_text)},
        ]
        
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        pred = parse_prediction(generated_text)
        
        y_true.append(label)
        y_pred.append(pred)
        raw_outputs.append(generated_text)
    
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "raw_outputs": raw_outputs,
    }


# =============================================================================
# METRICS
# =============================================================================

def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute classification metrics"""
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    
    # Specificity
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics["tn"] = int(tn)
        metrics["fp"] = int(fp)
        metrics["fn"] = int(fn)
        metrics["tp"] = int(tp)
    
    return metrics


def print_results(metrics: Dict[str, float], model_name: str, logger: logging.Logger):
    """Print formatted results"""
    
    logger.info("="*60)
    logger.info(f"ZERO-SHOT RESULTS: {model_name}")
    logger.info("="*60)
    logger.info("\nClassification Metrics:")
    logger.info(f"  Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
    logger.info(f"  Precision:   {metrics['precision']:.4f}")
    logger.info(f"  Recall:      {metrics['recall']:.4f}")
    logger.info(f"  F1 Score:    {metrics['f1']:.4f}")
    logger.info(f"  Specificity: {metrics.get('specificity', 0):.4f}")
    if 'auc_roc' in metrics:
        logger.info(f"  AUC-ROC:     {metrics['auc_roc']:.4f}")
    logger.info("\nConfusion Matrix:")
    logger.info(f"  True Negatives (TN):  {metrics.get('tn', 0)}")
    logger.info(f"  False Positives (FP): {metrics.get('fp', 0)}")
    logger.info(f"  False Negatives (FN): {metrics.get('fn', 0)}")
    logger.info(f"  True Positives (TP):  {metrics.get('tp', 0)}")
    logger.info("="*60)


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Text Zero-Shot for Framingham CHD")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV")
    parser.add_argument("--model", type=str, default="qwen2.5-3b", choices=list(TEXT_MODELS.keys()))
    parser.add_argument("--all-models", action="store_true", help="Evaluate all models")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--output-dir", type=str, default="./outputs/text_zsl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def evaluate_model(model_key: str, df: pd.DataFrame, config: Config, logger: logging.Logger) -> Dict[str, Any]:
    """Evaluate a single model"""
    
    config.model_key = model_key
    
    logger.info(f"\nEvaluating: {model_key} ({config.model_name})")
    
    try:
        model, tokenizer = load_model(config)
        results = run_inference(model, tokenizer, df, config.device)
        metrics = compute_metrics(results["y_true"], results["y_pred"])
        print_results(metrics, model_key, logger)
        
        # Clean up
        del model, tokenizer
        torch.cuda.empty_cache()
        
        return {"status": "success", "metrics": metrics}
    
    except Exception as e:
        logger.info(f"ERROR: {e}")
        return {"status": "error", "error": str(e)}


def main():
    args = parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logging(args.output_dir, f"text_zsl_{timestamp}")
    
    logger.info("="*60)
    logger.info("TEXT ZERO-SHOT - FRAMINGHAM CHD PREDICTION")
    logger.info("="*60)
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load data
    logger.info(f"Loading data: {args.data}")
    df = prepare_data(args.data, args.max_samples)
    logger.info(f"Samples: {len(df)}, Positive rate: {df[TARGET_COL].mean():.1%}")
    
    config = Config(
        use_4bit=not args.no_4bit,
        max_samples=args.max_samples,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    
    # Evaluate
    if args.all_models:
        all_results = {}
        for model_key in TEXT_MODELS.keys():
            results = evaluate_model(model_key, df, config, logger)
            all_results[model_key] = results
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("SUMMARY - ALL MODELS")
        logger.info("="*60)
        logger.info(f"{'Model':<20} {'Accuracy':<12} {'F1':<12} {'Precision':<12} {'Recall':<12} {'Specificity':<12}")
        logger.info("-"*80)
        for model_key, result in all_results.items():
            if result["status"] == "success":
                m = result["metrics"]
                logger.info(f"{model_key:<20} {m['accuracy']:<12.4f} {m['f1']:<12.4f} {m['precision']:<12.4f} {m['recall']:<12.4f} {m.get('specificity', 0):<12.4f}")
            else:
                logger.info(f"{model_key:<20} ERROR: {result.get('error', 'Unknown')}")
        
        results_path = os.path.join(config.results_dir, "all_results.json")
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        logger.info(f"\nAll results saved to: {results_path}")
    
    else:
        results = evaluate_model(args.model, df, config, logger)
        results_path = os.path.join(config.results_dir, f"{args.model}_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"\nResults saved to: {results_path}")
    
    logger.info("\n" + "="*60)
    logger.info("FILE LOCATIONS")
    logger.info("="*60)
    logger.info(f"Results directory: {config.results_dir}")
    logger.info(f"Logs directory: {config.logs_dir}")
    logger.info(f"Datasets directory: {config.datasets_dir}")


if __name__ == "__main__":
    main()
