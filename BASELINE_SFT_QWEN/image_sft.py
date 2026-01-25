#!/usr/bin/env python3
"""
=============================================================================
IMAGE SFT - NIH Chest X-Ray Multi-Label Classification (COMPLETE SINGLE FILE)
=============================================================================
Production-grade SFT for medical image classification with:
- All configs, data loading, training, checkpointing, metrics in ONE file
- Resume training from any checkpoint
- Saves ALL checkpoints (every epoch + best)
- Exact label masking
- Multi-label classification (15 conditions)
- Multiple VLM support

Usage:
    # Train from scratch
    python image_sft.py --data /path/to/Data_Entry.csv --image-dir /path/to/images --epochs 10
    
    # Resume training
    python image_sft.py --data /path/to/Data_Entry.csv --image-dir /path/to/images \
        --epochs 15 --resume ./checkpoints/epoch_5
=============================================================================
"""

import os
import sys
import json
import random
import re
import time
import argparse
import logging
import subprocess
import zipfile
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from PIL import Image

from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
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
    """Complete configuration for image SFT"""
    # Model
    model_key: str = "qwen2-vl-2b"
    model_name: str = field(init=False)
    
    # LoRA
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.1
    lora_target_modules: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    
    # Training
    num_epochs: int = 10
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    
    # Data
    max_seq_length: int = 256
    image_size: int = 512
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15
    
    # Features
    use_4bit: bool = True
    mixed_precision: bool = True
    
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_metric: str = "val_macro_f1"
    early_stopping_mode: str = "max"
    
    # Paths
    project_root: str = "./outputs/image_sft"
    seed: int = 42
    device: str = "cuda"
    
    def __post_init__(self):
        self.model_name = VISION_MODELS.get(self.model_key, self.model_key)
        self.datasets_dir = os.path.join(self.project_root, "datasets")
        self.checkpoint_dir = os.path.join(self.project_root, "checkpoints")
        self.results_dir = os.path.join(self.project_root, "results")
        self.logs_dir = os.path.join(self.project_root, "logs")
        os.makedirs(self.datasets_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
    
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2, default=str)
    
    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# =============================================================================
# UTILITIES
# =============================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_random_states() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_random_states(states: Dict[str, Any]):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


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
# DATASET DOWNLOAD
# =============================================================================

def download_nih_dataset(datasets_dir: str, logger: Optional[logging.Logger] = None) -> Tuple[str, str]:
    """Download NIH Chest X-Ray dataset from Kaggle"""
    dataset_dir = os.path.join(datasets_dir, "nih-chest-xrays")
    csv_path = os.path.join(dataset_dir, "Data_Entry_2017.csv")
    images_dir = os.path.join(dataset_dir, "images")
    
    # Check if already downloaded
    if os.path.exists(csv_path) and os.path.exists(images_dir):
        if logger:
            logger.info(f"Dataset already exists at {dataset_dir}")
        else:
            print(f"Dataset already exists at {dataset_dir}")
        return csv_path, images_dir
    
    if logger:
        logger.info("="*60)
        logger.info("DOWNLOADING NIH CHEST X-RAY DATASET")
        logger.info("="*60)
        logger.info(f"Download location: {dataset_dir}")
        logger.info("Downloading FULL dataset (~42GB). This will take time...")
    else:
        print("="*60)
        print("DOWNLOADING NIH CHEST X-RAY DATASET")
        print("="*60)
        print(f"Download location: {dataset_dir}")
        print("Downloading FULL dataset (~42GB). This will take time...")
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Check for Kaggle credentials
    kaggle_dir = os.path.expanduser("~/.kaggle")
    kaggle_json = os.path.join(kaggle_dir, "kaggle.json")
    
    if not os.path.exists(kaggle_json):
        raise FileNotFoundError(
            f"Kaggle credentials not found at {kaggle_json}. "
            "Please create kaggle.json with your username and key. "
            "See: https://github.com/Kaggle/kaggle-api#api-credentials"
        )
    
    # Download using Kaggle API
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        api.dataset_download_files(
            dataset='nih-chest-xrays/data',
            path=dataset_dir,
            quiet=False,
            unzip=True
        )
        
        # Find the actual CSV file (might be Data_Entry_2017.csv or Data_Entry.csv)
        for csv_file in ["Data_Entry_2017.csv", "Data_Entry.csv"]:
            if os.path.exists(os.path.join(dataset_dir, csv_file)):
                csv_path = os.path.join(dataset_dir, csv_file)
                break
        
        # Find images directory
        for img_dir_name in ["images", "images_001", "images_002"]:
            potential_dir = os.path.join(dataset_dir, img_dir_name)
            if os.path.isdir(potential_dir):
                # If images are in subdirectories, find the actual images
                if img_dir_name.startswith("images_"):
                    # Images might be in subdirectories
                    for root, dirs, files in os.walk(potential_dir):
                        if files and any(f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in files):
                            images_dir = root
                            break
                else:
                    images_dir = potential_dir
                break
        
        # If images are in multiple subdirectories, use parent
        if not os.path.exists(images_dir):
            # Search for any directory with images
            for root, dirs, files in os.walk(dataset_dir):
                if files and any(f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in files[:10]):
                    images_dir = root
                    break
        
        if logger:
            logger.info(f"✓ Download complete! CSV: {csv_path}, Images: {images_dir}")
        else:
            print(f"✓ Download complete! CSV: {csv_path}, Images: {images_dir}")
        
        return csv_path, images_dir
        
    except ImportError:
        # Fallback to command line
        if logger:
            logger.info("Kaggle API not available, trying command line...")
        else:
            print("Kaggle API not available, trying command line...")
        
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "nih-chest-xrays/data", "-p", dataset_dir, "--unzip"],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Failed to download dataset: {result.stderr}")
        
        # Find files
        for csv_file in ["Data_Entry_2017.csv", "Data_Entry.csv"]:
            if os.path.exists(os.path.join(dataset_dir, csv_file)):
                csv_path = os.path.join(dataset_dir, csv_file)
                break
        
        # Find images
        for root, dirs, files in os.walk(dataset_dir):
            if files and any(f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in files[:10]):
                images_dir = root
                break
        
        return csv_path, images_dir


# =============================================================================
# DATA PROCESSING
# =============================================================================

def parse_findings(label_str: str) -> List[str]:
    """Parse findings from NIH label string"""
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


def binary_to_findings(binary: np.ndarray) -> List[str]:
    """Convert binary vector to findings list"""
    findings = []
    for i, val in enumerate(binary):
        if val > 0.5:
            findings.append(NIH_CONDITIONS[i])
    return findings if findings else ["No Finding"]


class NIHCXRDataset(Dataset):
    """Dataset for NIH Chest X-Ray classification"""
    
    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        processor,
        max_length: int = 256,
        image_size: int = 512,
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.processor = processor
        self.max_length = max_length
        self.image_size = image_size
    
    def __len__(self):
        return len(self.df)
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Load and resize image"""
        img = Image.open(image_path).convert("RGB")
        if max(img.size) > self.image_size:
            img.thumbnail((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        return img
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        
        # Image path
        image_name = row["Image Index"]
        image_path = os.path.join(self.image_dir, image_name)
        
        # Parse labels
        findings = parse_findings(row.get("Finding Labels", "No Finding"))
        binary_label = findings_to_binary(findings)
        answer_text = ", ".join(findings)
        
        return {
            "image_path": image_path,
            "findings": findings,
            "binary_label": binary_label,
            "answer_text": answer_text,
        }


class VLMDataCollator:
    """Collator for vision-language models"""
    
    def __init__(self, processor, max_length: int = 256, image_size: int = 512):
        self.processor = processor
        self.max_length = max_length
        self.image_size = image_size
        
        self.question = "You are a radiologist analyzing a chest X-ray. Identify all present medical conditions from this list: " + \
                       ", ".join(NIH_CONDITIONS) + ". Respond with only the condition names separated by commas. If no conditions are present, respond with 'No Finding'."
    
    def _load_image(self, path: str) -> Image.Image:
        img = Image.open(path).convert("RGB")
        if max(img.size) > self.image_size:
            img.thumbnail((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        return img
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = []
        images = []
        binary_labels = []
        
        for sample in batch:
            image = self._load_image(sample["image_path"])
            images.append(image)
            binary_labels.append(sample["binary_label"])
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.question}
                ]},
                {"role": "assistant", "content": sample["answer_text"]}
            ]
            
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)
        
        # Process
        inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        # Create labels with proper masking
        labels = inputs["input_ids"].clone()
        
        # Create inference prompt (without assistant response) to find where to mask
        inference_texts = []
        for image in images:
            inference_messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.question}
                ]}
            ]
            inference_text = self.processor.apply_chat_template(inference_messages, tokenize=False, add_generation_prompt=True)
            inference_texts.append(inference_text)
        
        # Tokenize inference prompts to find mask length
        inference_inputs = self.processor(
            text=inference_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        # Mask input portion (user prompt) - only train on assistant response
        inference_lengths = (inference_inputs["input_ids"] != self.processor.tokenizer.pad_token_id).sum(dim=1)
        label_lengths = (labels != self.processor.tokenizer.pad_token_id).sum(dim=1)
        
        for i in range(len(batch)):
            mask_length = inference_lengths[i].item()
            label_len = label_lengths[i].item()
            if mask_length < label_len:
                labels[i][:mask_length] = -100
        
        # Also mask padding tokens
        if self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        inputs["labels"] = labels
        
        # Add binary labels
        inputs["binary_labels"] = torch.tensor(np.array(binary_labels), dtype=torch.float32)
        
        # Close images
        for img in images:
            img.close()
        
        return inputs


def prepare_data(
    data_path: str,
    image_dir: str,
    processor,
    config: Config,
    max_samples: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Prepare dataloaders - uses complete dataset (max_samples ignored)"""
    
    df = pd.read_csv(data_path)
    
    # Note: max_samples is kept for API compatibility but not used
    # to ensure we use the complete dataset
    
    # Split by patient
    patient_col = "Patient ID" if "Patient ID" in df.columns else df.columns[0]
    patients = df[patient_col].unique()
    np.random.shuffle(patients)
    
    n_train = int(len(patients) * config.train_split)
    n_val = int(len(patients) * config.val_split)
    
    train_patients = set(patients[:n_train])
    val_patients = set(patients[n_train:n_train + n_val])
    test_patients = set(patients[n_train + n_val:])
    
    train_df = df[df[patient_col].isin(train_patients)]
    val_df = df[df[patient_col].isin(val_patients)]
    test_df = df[df[patient_col].isin(test_patients)]
    
    # Filter out rows with missing images
    def check_image_exists(row):
        image_name = row["Image Index"]
        image_path = os.path.join(image_dir, image_name)
        return os.path.exists(image_path)
    
    train_df = train_df[train_df.apply(check_image_exists, axis=1)]
    val_df = val_df[val_df.apply(check_image_exists, axis=1)]
    test_df = test_df[test_df.apply(check_image_exists, axis=1)]
    
    print(f"Data splits (after filtering): Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # Datasets
    train_dataset = NIHCXRDataset(train_df, image_dir, processor, config.max_seq_length, config.image_size)
    val_dataset = NIHCXRDataset(val_df, image_dir, processor, config.max_seq_length, config.image_size)
    test_dataset = NIHCXRDataset(test_df, image_dir, processor, config.max_seq_length, config.image_size)
    
    collator = VLMDataCollator(processor, config.max_seq_length, config.image_size)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
    
    return train_loader, val_loader, test_loader


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(config: Config, resume_path: Optional[str] = None):
    """Load VLM with LoRA"""
    
    print(f"Loading model: {config.model_name}")
    
    # Quantization
    bnb_config = None
    if config.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    
    # Processor
    processor = AutoProcessor.from_pretrained(
        config.model_name,
        trust_remote_code=True,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )
    
    # Model
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        config.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if not config.use_4bit else None,
    )
    
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)
    
    model.config.use_cache = False
    
    # LoRA
    if resume_path and os.path.exists(os.path.join(resume_path, "lora_adapter")):
        print(f"Loading LoRA from: {resume_path}")
        model = PeftModel.from_pretrained(model, os.path.join(resume_path, "lora_adapter"), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    
    model.print_trainable_parameters()
    
    return model, processor


# =============================================================================
# CHECKPOINT MANAGEMENT
# =============================================================================

def save_checkpoint(path, model, processor, optimizer, scheduler, scaler, epoch, global_step, metrics, config):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(os.path.join(path, "lora_adapter"))
    processor.save_pretrained(os.path.join(path, "processor"))
    
    training_state = {
        "epoch": epoch, "global_step": global_step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "random_states": get_random_states(),
    }
    torch.save(training_state, os.path.join(path, "training_state.pt"))
    
    with open(os.path.join(path, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    config.save(os.path.join(path, "config.json"))
    print(f"Checkpoint saved: {path}")


def load_checkpoint(path, optimizer, scheduler, scaler) -> Dict[str, Any]:
    state = torch.load(os.path.join(path, "training_state.pt"), map_location="cpu")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler and state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    set_random_states(state["random_states"])
    print(f"Resumed from epoch {state['epoch']}")
    return state


# =============================================================================
# METRICS
# =============================================================================

def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute multi-label classification metrics"""
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "exact_match": accuracy_score(y_true, y_pred),
    }


# =============================================================================
# TRAINING
# =============================================================================

def parse_conditions(text: str) -> List[str]:
    """Parse conditions from generated text"""
    detected = []
    text_lower = text.lower()
    
    for cond in NIH_CONDITIONS:
        if cond.lower() in text_lower or cond.replace("_", " ").lower() in text_lower:
            detected.append(cond)
    
    if not detected:
        if any(w in text_lower for w in ["normal", "no finding", "no abnormal"]):
            detected = ["No Finding"]
    
    return detected if detected else ["No Finding"]


def validate(model, processor, val_loader, device: str, max_val_samples: int = 500) -> Dict[str, float]:
    """Validation with actual model inference"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    all_true = []
    all_pred = []
    
    question = "You are a radiologist analyzing a chest X-ray. Identify all present medical conditions from this list: " + \
               ", ".join(NIH_CONDITIONS) + ". Respond with only the condition names separated by commas. If no conditions are present, respond with 'No Finding'."
    
    samples_processed = 0
    
    for batch in tqdm(val_loader, desc="Validating", leave=False):
        if samples_processed >= max_val_samples:
            break
            
        binary_labels = batch.pop("binary_labels")
        batch_for_loss = {k: v.to(device) for k, v in batch.items()}
        
        with torch.no_grad():
            # Compute loss
            outputs = model(**batch_for_loss)
            total_loss += outputs.loss.item()
            
            # Generate predictions
            input_ids = batch_for_loss["input_ids"]
            pixel_values = batch_for_loss.get("pixel_values")
            
            # Generate text for each sample in batch
            for i in range(input_ids.shape[0]):
                if samples_processed >= max_val_samples:
                    break
                    
                # Create inference input
                single_input_ids = input_ids[i:i+1]
                single_pixel_values = pixel_values[i:i+1] if pixel_values is not None else None
                
                # Generate
                generate_kwargs = {
                    "input_ids": single_input_ids,
                    "max_new_tokens": 50,
                    "do_sample": False,
                    "pad_token_id": processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
                }
                if single_pixel_values is not None:
                    generate_kwargs["pixel_values"] = single_pixel_values
                
                generated_ids = model.generate(**generate_kwargs)
                
                # Decode only the new tokens
                generated_text = processor.tokenizer.decode(
                    generated_ids[0][single_input_ids.shape[1]:], 
                    skip_special_tokens=True
                )
                
                # Parse conditions from generated text
                pred_conditions = parse_conditions(generated_text)
                pred_binary = findings_to_binary(pred_conditions)
                
                all_true.append(binary_labels[i].numpy())
                all_pred.append(pred_binary)
                samples_processed += 1
        
        num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    metrics = compute_multilabel_metrics(np.array(all_true), np.array(all_pred))
    
    return {"val_loss": avg_loss, **{f"val_{k}": v for k, v in metrics.items()}}


def train(model, processor, train_loader, val_loader, config, logger, resume_path=None):
    """Training loop"""
    device = config.device
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    
    steps_per_epoch = len(train_loader) // config.gradient_accumulation_steps
    total_steps = steps_per_epoch * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = GradScaler() if config.mixed_precision else None
    
    start_epoch = 1
    global_step = 0
    best_metric = 0.0
    
    if resume_path:
        state = load_checkpoint(resume_path, optimizer, scheduler, scaler)
        start_epoch = state["epoch"] + 1
        global_step = state["global_step"]
    
    logger.info(f"Training epochs {start_epoch} to {config.num_epochs}")
    
    patience_counter = 0
    
    for epoch in range(start_epoch, config.num_epochs + 1):
        model.train()
        epoch_loss = 0
        num_batches = 0
        
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for step, batch in enumerate(pbar):
            binary_labels = batch.pop("binary_labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            
            if config.mixed_precision and scaler:
                with autocast():
                    outputs = model(**batch)
                    loss = outputs.loss / config.gradient_accumulation_steps
                scaler.scale(loss).backward()
            else:
                outputs = model(**batch)
                loss = outputs.loss / config.gradient_accumulation_steps
                loss.backward()
            
            epoch_loss += loss.item() * config.gradient_accumulation_steps
            num_batches += 1
            
            if (step + 1) % config.gradient_accumulation_steps == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
            
            pbar.set_postfix({"loss": f"{loss.item() * config.gradient_accumulation_steps:.4f}"})
        
        avg_loss = epoch_loss / num_batches
        val_metrics = validate(model, processor, val_loader, device)
        
        logger.info(f"Epoch {epoch}: train_loss={avg_loss:.4f}, " + 
                   ", ".join([f"{k}={v:.4f}" for k, v in val_metrics.items()]))
        
        # Save checkpoint
        metrics = {"epoch": epoch, "train_loss": avg_loss, **val_metrics}
        save_checkpoint(
            os.path.join(config.checkpoint_dir, f"epoch_{epoch}"),
            model, processor, optimizer, scheduler, scaler, epoch, global_step, metrics, config
        )
        
        # Best checkpoint
        current = val_metrics.get(config.early_stopping_metric, 0)
        if current > best_metric:
            best_metric = current
            save_checkpoint(
                os.path.join(config.checkpoint_dir, "best"),
                model, processor, optimizer, scheduler, scaler, epoch, global_step, metrics, config
            )
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
    
    logger.info(f"Training complete! Best {config.early_stopping_metric}: {best_metric:.4f}")
    return {"best_metric": best_metric}


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Image SFT for NIH CXR")
    parser.add_argument("--data", type=str, default=None, help="Path to Data_Entry CSV (auto-downloads if not provided)")
    parser.add_argument("--image-dir", type=str, default=None, help="Path to images directory (auto-downloads if not provided)")
    parser.add_argument("--model", type=str, default="qwen2-vl-2b", choices=list(VISION_MODELS.keys()))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="./outputs/image_sft")
    parser.add_argument("--max-samples", type=int, default=None, help="DEPRECATED: Not used, full dataset is always used")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    
    config = Config(
        model_key=args.model,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        project_root=args.output_dir,
        seed=args.seed,
        use_4bit=not args.no_4bit,
    )
    config.__post_init__()
    
    set_seed(config.seed)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = setup_logging(config.logs_dir, f"image_sft_{timestamp}")
    
    logger.info("="*60)
    logger.info("IMAGE SFT - NIH CHEST X-RAY")
    logger.info("="*60)
    logger.info(f"Model: {config.model_name}")
    
    # Download dataset if not provided
    if args.data is None or args.image_dir is None:
        logger.info("Dataset paths not provided, downloading dataset...")
        data_path, image_dir = download_nih_dataset(config.datasets_dir, logger)
    else:
        data_path = args.data
        image_dir = args.image_dir
    
    logger.info(f"Data CSV: {data_path}")
    logger.info(f"Image directory: {image_dir}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    model, processor = load_model(config, args.resume)
    train_loader, val_loader, test_loader = prepare_data(
        data_path, image_dir, processor, config, args.max_samples
    )
    
    results = train(model, processor, train_loader, val_loader, config, logger, args.resume)
    
    # Print all metrics
    logger.info("="*60)
    logger.info("FINAL TRAINING RESULTS")
    logger.info("="*60)
    logger.info(f"Best {config.early_stopping_metric}: {results.get('best_metric', 'N/A'):.4f}")
    
    # Load best checkpoint metrics for detailed results
    best_checkpoint = os.path.join(config.checkpoint_dir, "best", "metrics.json")
    if os.path.exists(best_checkpoint):
        with open(best_checkpoint, 'r') as f:
            best_metrics = json.load(f)
        logger.info("\nBest Checkpoint Metrics:")
        for key, value in sorted(best_metrics.items()):
            if isinstance(value, (int, float)):
                logger.info(f"  {key}: {value:.4f}")
            else:
                logger.info(f"  {key}: {value}")
    
    # Save results to results directory
    results_path = os.path.join(config.results_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("\n" + "="*60)
    logger.info("FILE LOCATIONS")
    logger.info("="*60)
    logger.info(f"Results saved to: {results_path}")
    logger.info(f"Checkpoints saved to: {config.checkpoint_dir}")
    logger.info(f"Dataset stored at: {config.datasets_dir}")
    logger.info(f"Logs stored at: {config.logs_dir}")


if __name__ == "__main__":
    main()
