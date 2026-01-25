#!/usr/bin/env python3
"""
=============================================================================
VIDEO SFT - EchoNet Ejection Fraction Prediction (COMPLETE SINGLE FILE)
=============================================================================
Production-grade SFT for video-based regression with:
- All configs, data loading, training, checkpointing, metrics in ONE file
- Resume training from any checkpoint
- Saves ALL checkpoints (every epoch + best)
- Exact label masking
- Frame extraction from videos
- Vision and text-only modes

Usage:
    # Train vision model
    python video_sft.py --data /path/to/FileList.csv --video-dir /path/to/Videos --epochs 10
    
    # Train text-only model
    python video_sft.py --data /path/to/FileList.csv --mode text --model qwen2.5-3b --epochs 10
    
    # Resume training
    python video_sft.py --data /path/to/FileList.csv --epochs 15 --resume ./checkpoints/epoch_5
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
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from scipy.stats import pearsonr, spearmanr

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
    "severely_reduced": (0, 30, "Severely reduced EF (<30%)"),
    "moderately_reduced": (30, 40, "Moderately reduced EF (30-40%)"),
    "mildly_reduced": (40, 50, "Mildly reduced EF (40-50%)"),
    "normal": (50, 70, "Normal EF (50-70%)"),
    "hyperdynamic": (70, 100, "Hyperdynamic EF (>70%)"),
}

@dataclass
class Config:
    """Configuration for video SFT"""
    model_key: str = "qwen2-vl-2b"
    model_name: str = field(init=False)
    mode: str = "vision"  # "vision" or "text"
    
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
    max_seq_length: int = 512
    num_frames: int = 4
    frame_size: int = 224
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15
    
    # Features
    use_4bit: bool = True
    mixed_precision: bool = True
    
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_metric: str = "val_mae"
    early_stopping_mode: str = "min"
    
    # Paths
    project_root: str = "./outputs/video_sft"
    seed: int = 42
    device: str = "cuda"
    
    def __post_init__(self):
        if self.mode == "vision":
            self.model_name = VISION_MODELS.get(self.model_key, self.model_key)
        else:
            self.model_name = TEXT_MODELS.get(self.model_key, self.model_key)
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


# =============================================================================
# UTILITIES
# =============================================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_random_states():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_random_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] and torch.cuda.is_available():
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


def get_ef_category(ef: float) -> str:
    """Get clinical category for EF value"""
    for cat, (low, high, desc) in EF_CATEGORIES.items():
        if low <= ef < high:
            return desc
    return "Normal EF"


# =============================================================================
# DATASET DOWNLOAD
# =============================================================================

def download_echonet_dataset(datasets_dir: str, logger: Optional[logging.Logger] = None) -> Tuple[str, str]:
    """Download EchoNet-Dynamic dataset from Kaggle"""
    dataset_dir = os.path.join(datasets_dir, "echonet-dynamic")
    csv_path = os.path.join(dataset_dir, "FileList.csv")
    videos_dir = os.path.join(dataset_dir, "Videos")
    
    # Check if already downloaded
    if os.path.exists(csv_path) and os.path.exists(videos_dir):
        if logger:
            logger.info(f"Dataset already exists at {dataset_dir}")
        else:
            print(f"Dataset already exists at {dataset_dir}")
        return csv_path, videos_dir
    
    if logger:
        logger.info("="*60)
        logger.info("DOWNLOADING ECHONET-DYNAMIC DATASET")
        logger.info("="*60)
        logger.info(f"Download location: {dataset_dir}")
        logger.info("Downloading FULL dataset (~7GB). This will take time...")
    else:
        print("="*60)
        print("DOWNLOADING ECHONET-DYNAMIC DATASET")
        print("="*60)
        print(f"Download location: {dataset_dir}")
        print("Downloading FULL dataset (~7GB). This will take time...")
    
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
            dataset='mahnurrahman/echonet-dynamic',
            path=dataset_dir,
            quiet=False,
            unzip=True
        )
        
        # Find the actual CSV and Videos directory
        # Dataset might be in subdirectory
        for root, dirs, files in os.walk(dataset_dir):
            if "FileList.csv" in files:
                csv_path = os.path.join(root, "FileList.csv")
            if "Videos" in dirs:
                videos_dir = os.path.join(root, "Videos")
        
        # If not found, check common locations
        possible_paths = [
            os.path.join(dataset_dir, "EchoNet-Dynamic"),
            os.path.join(dataset_dir, "echonet-dynamic"),
            dataset_dir
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                potential_csv = os.path.join(path, "FileList.csv")
                potential_videos = os.path.join(path, "Videos")
                if os.path.exists(potential_csv):
                    csv_path = potential_csv
                if os.path.exists(potential_videos):
                    videos_dir = potential_videos
        
        if logger:
            logger.info(f"✓ Download complete! CSV: {csv_path}, Videos: {videos_dir}")
        else:
            print(f"✓ Download complete! CSV: {csv_path}, Videos: {videos_dir}")
        
        return csv_path, videos_dir
        
    except ImportError:
        # Fallback to command line
        if logger:
            logger.info("Kaggle API not available, trying command line...")
        else:
            print("Kaggle API not available, trying command line...")
        
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "mahnurrahman/echonet-dynamic", "-p", dataset_dir, "--unzip"],
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Failed to download dataset: {result.stderr}")
        
        # Find files
        for root, dirs, files in os.walk(dataset_dir):
            if "FileList.csv" in files:
                csv_path = os.path.join(root, "FileList.csv")
            if "Videos" in dirs:
                videos_dir = os.path.join(root, "Videos")
        
        return csv_path, videos_dir


# =============================================================================
# FRAME EXTRACTION
# =============================================================================

def extract_frames_from_video(video_path: str, num_frames: int = 4) -> List[np.ndarray]:
    """Extract frames from video file"""
    try:
        import cv2
    except ImportError:
        print("OpenCV not found, using placeholder frames")
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(num_frames)]
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        cap.release()
        return [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(num_frames)]
    
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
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

class EchoNetTextDataset(Dataset):
    """Text-only dataset for EchoNet"""
    
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 512):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.df)
    
    def _create_text_description(self, row) -> str:
        """Create text description from metadata"""
        parts = []
        parts.append(f"Echocardiogram study")
        
        if "ESV" in row and not pd.isna(row["ESV"]):
            parts.append(f"End-systolic volume: {row['ESV']:.1f} mL")
        if "EDV" in row and not pd.isna(row["EDV"]):
            parts.append(f"End-diastolic volume: {row['EDV']:.1f} mL")
        if "FrameHeight" in row:
            parts.append(f"Frame dimensions: {row.get('FrameHeight', 0)}x{row.get('FrameWidth', 0)}")
        if "FPS" in row:
            parts.append(f"Frame rate: {row.get('FPS', 0)} fps")
        
        return "\n".join(parts)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        ef = float(row["EF"])
        
        study_desc = self._create_text_description(row)
        category = get_ef_category(ef)
        
        system = "You are a cardiologist analyzing echocardiogram data to assess left ventricular function."
        question = f"Based on this echocardiogram data, estimate the ejection fraction (EF) percentage.\n\n{study_desc}"
        answer = f"The ejection fraction is {ef:.1f}%. Clinical assessment: {category}"
        
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        
        full_prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        encoding = self.tokenizer(
            full_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        
        # Mask input tokens
        inference_prompt = self.tokenizer.apply_chat_template(
            messages[:2], tokenize=False, add_generation_prompt=True
        )
        inference_len = len(self.tokenizer(inference_prompt, truncation=True, max_length=self.max_length)["input_ids"])
        labels[:inference_len] = -100
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "ef_value": ef,
        }


class EchoNetVisionDataset(Dataset):
    """Vision dataset for EchoNet"""
    
    def __init__(self, df: pd.DataFrame, video_dir: str, processor, num_frames: int = 4, frame_size: int = 224):
        self.df = df.reset_index(drop=True)
        self.video_dir = video_dir
        self.processor = processor
        self.num_frames = num_frames
        self.frame_size = frame_size
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        ef = float(row["EF"])
        video_name = row.get("FileName", f"{idx}.avi")
        # Add .avi extension if not present
        if not video_name.endswith('.avi'):
            video_name = video_name + '.avi'
        video_path = os.path.join(self.video_dir, video_name)
        
        # Extract frames
        frames = extract_frames_from_video(video_path, self.num_frames)
        
        # Convert to PIL
        pil_frames = []
        for frame in frames:
            img = Image.fromarray(frame).resize((self.frame_size, self.frame_size))
            pil_frames.append(img)
        
        return {
            "frames": pil_frames,
            "ef_value": ef,
            "video_name": video_name,
        }


class VisionCollator:
    """Collator for vision model"""
    
    def __init__(self, processor, num_frames: int = 4):
        self.processor = processor
        self.num_frames = num_frames
        self.question = "You are a cardiologist analyzing an echocardiogram. Estimate the left ventricular ejection fraction (EF) as a percentage. Respond with the EF value followed by a percentage sign (e.g., '55%')."
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = []
        all_images = []
        ef_values = []
        
        for sample in batch:
            frames = sample["frames"]
            ef = sample["ef_value"]
            ef_values.append(ef)
            
            category = get_ef_category(ef)
            answer = f"The ejection fraction is {ef:.1f}%. {category}"
            
            # Use first frame as representative
            image = frames[0]
            all_images.append(image)
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.question}
                ]},
                {"role": "assistant", "content": answer}
            ]
            
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            texts.append(text)
        
        inputs = self.processor(
            text=texts,
            images=all_images,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        
        # Create labels with proper masking
        labels = inputs["input_ids"].clone()
        
        # Create inference prompt (without assistant response) to find where to mask
        inference_texts = []
        for image in all_images:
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
            images=all_images,
            padding=True,
            truncation=True,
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
        inputs["ef_values"] = torch.tensor(ef_values, dtype=torch.float32)
        
        return inputs


def prepare_data(data_path: str, video_dir: str, processor_or_tokenizer, config: Config, max_samples: Optional[int] = None):
    """Prepare dataloaders - uses complete dataset (max_samples ignored)"""
    
    df = pd.read_csv(data_path)
    
    # Filter to rows with EF
    if "EF" in df.columns:
        df = df.dropna(subset=["EF"])
    
    # Note: max_samples is kept for API compatibility but not used
    # to ensure we use the complete dataset
    
    # Split
    n = len(df)
    indices = np.random.permutation(n)
    n_train = int(n * config.train_split)
    n_val = int(n * config.val_split)
    
    train_df = df.iloc[indices[:n_train]]
    val_df = df.iloc[indices[n_train:n_train + n_val]]
    test_df = df.iloc[indices[n_train + n_val:]]
    
    # Filter out rows with missing videos
    def check_video_exists(row):
        video_name = row.get("FileName", f"{row.name}.avi")
        if not video_name.endswith('.avi'):
            video_name = video_name + '.avi'
        video_path = os.path.join(video_dir, video_name)
        return os.path.exists(video_path)
    
    train_df = train_df[train_df.apply(check_video_exists, axis=1)]
    val_df = val_df[val_df.apply(check_video_exists, axis=1)]
    test_df = test_df[test_df.apply(check_video_exists, axis=1)]
    
    print(f"Splits (after filtering): Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    if config.mode == "text":
        train_ds = EchoNetTextDataset(train_df, processor_or_tokenizer, config.max_seq_length)
        val_ds = EchoNetTextDataset(val_df, processor_or_tokenizer, config.max_seq_length)
        test_ds = EchoNetTextDataset(test_df, processor_or_tokenizer, config.max_seq_length)
        
        def collate_fn(batch):
            return {
                "input_ids": torch.stack([x["input_ids"] for x in batch]),
                "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
                "labels": torch.stack([x["labels"] for x in batch]),
                "ef_values": torch.tensor([x["ef_value"] for x in batch]),
            }
        
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)
    else:
        train_ds = EchoNetVisionDataset(train_df, video_dir, processor_or_tokenizer, config.num_frames, config.frame_size)
        val_ds = EchoNetVisionDataset(val_df, video_dir, processor_or_tokenizer, config.num_frames, config.frame_size)
        test_ds = EchoNetVisionDataset(test_df, video_dir, processor_or_tokenizer, config.num_frames, config.frame_size)
        
        collator = VisionCollator(processor_or_tokenizer, config.num_frames)
        train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collator)
        val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
        test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
    
    return train_loader, val_loader, test_loader


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(config: Config, resume_path: Optional[str] = None):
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
    
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    
    # LoRA
    if resume_path and os.path.exists(os.path.join(resume_path, "lora_adapter")):
        model = PeftModel.from_pretrained(model, os.path.join(resume_path, "lora_adapter"), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules), bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    
    model.print_trainable_parameters()
    return model, processor


# =============================================================================
# CHECKPOINT & METRICS
# =============================================================================

def save_checkpoint(path, model, processor, optimizer, scheduler, scaler, epoch, global_step, metrics, config):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(os.path.join(path, "lora_adapter"))
    processor.save_pretrained(os.path.join(path, "processor"))
    
    state = {
        "epoch": epoch, "global_step": global_step,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "random_states": get_random_states(),
    }
    torch.save(state, os.path.join(path, "training_state.pt"))
    with open(os.path.join(path, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    config.save(os.path.join(path, "config.json"))


def load_checkpoint(path, optimizer, scheduler, scaler):
    state = torch.load(os.path.join(path, "training_state.pt"), map_location="cpu")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler and state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    set_random_states(state["random_states"])
    return state


def compute_regression_metrics(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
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
        "mae": mae, "rmse": rmse, "r2": r2,
        "pearson_r": pearson_r, "spearman_r": spearman_r,
        "within_5_pct": within_5, "within_10_pct": within_10,
    }


# =============================================================================
# TRAINING
# =============================================================================

def parse_ef_from_text(text: str) -> float:
    """Parse EF value from generated text"""
    # Look for percentage pattern
    match = re.search(r'(\d+\.?\d*)\s*%', text)
    if match:
        return float(match.group(1))
    
    # Look for just a number
    match = re.search(r'\b(\d+\.?\d*)\b', text)
    if match:
        val = float(match.group(1))
        # Clamp to reasonable EF range
        return max(0.0, min(100.0, val))
    
    return 50.0  # Default fallback


def validate(model, val_loader, config, processor, max_val_samples: int = 200) -> Dict[str, float]:
    """Validation with actual model inference"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    all_true = []
    all_pred = []
    
    question = "You are a cardiologist analyzing an echocardiogram. Estimate the left ventricular ejection fraction (EF) as a percentage. Respond with the EF value followed by a percentage sign (e.g., '55%')."
    
    samples_processed = 0
    
    for batch in tqdm(val_loader, desc="Validating", leave=False):
        if samples_processed >= max_val_samples:
            break
            
        ef_values = batch.pop("ef_values")
        batch_for_loss = {k: v.to(config.device) for k, v in batch.items()}
        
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
                    "max_new_tokens": 20,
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
                
                # Parse EF from generated text
                pred_ef = parse_ef_from_text(generated_text)
                
                all_true.append(ef_values[i].item())
                all_pred.append(pred_ef)
                samples_processed += 1
        
        num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    metrics = compute_regression_metrics(all_true, all_pred)
    
    return {"val_loss": avg_loss, **{f"val_{k}": v for k, v in metrics.items()}}


def train(model, processor, train_loader, val_loader, config, logger, resume_path=None):
    """Training loop"""
    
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
    best_metric = float("inf")
    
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
            ef_values = batch.pop("ef_values")
            batch = {k: v.to(config.device) for k, v in batch.items()}
            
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
        val_metrics = validate(model, val_loader, config, processor)
        
        logger.info(f"Epoch {epoch}: train_loss={avg_loss:.4f}, val_mae={val_metrics['val_mae']:.2f}%")
        
        metrics = {"epoch": epoch, "train_loss": avg_loss, **val_metrics}
        save_checkpoint(
            os.path.join(config.checkpoint_dir, f"epoch_{epoch}"),
            model, processor, optimizer, scheduler, scaler, epoch, global_step, metrics, config
        )
        
        current = val_metrics.get(config.early_stopping_metric, float("inf"))
        if current < best_metric:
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
    
    logger.info(f"Training complete! Best MAE: {best_metric:.2f}%")
    return {"best_mae": best_metric}


# =============================================================================
# MAIN
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Video SFT for EchoNet EF Prediction")
    parser.add_argument("--data", type=str, default=None, help="Path to FileList.csv (auto-downloads if not provided)")
    parser.add_argument("--video-dir", type=str, default=None, help="Path to Videos directory (auto-downloads if not provided)")
    parser.add_argument("--model", type=str, default="qwen2-vl-2b")
    parser.add_argument("--mode", type=str, default="vision", choices=["vision", "text"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="./outputs/video_sft")
    parser.add_argument("--max-samples", type=int, default=None, help="DEPRECATED: Not used, full dataset is always used")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    
    config = Config(
        model_key=args.model,
        mode=args.mode,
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
    logger = setup_logging(config.logs_dir, f"video_sft_{timestamp}")
    
    logger.info("="*60)
    logger.info("VIDEO SFT - ECHONET EF PREDICTION")
    logger.info("="*60)
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Mode: {config.mode}")
    
    # Download dataset if not provided
    if args.data is None or args.video_dir is None:
        logger.info("Dataset paths not provided, downloading dataset...")
        data_path, video_dir = download_echonet_dataset(config.datasets_dir, logger)
    else:
        data_path = args.data
        video_dir = args.video_dir
    
    logger.info(f"Data CSV: {data_path}")
    logger.info(f"Video directory: {video_dir}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    model, processor = load_model(config, args.resume)
    train_loader, val_loader, test_loader = prepare_data(
        data_path, video_dir, processor, config, args.max_samples
    )
    
    results = train(model, processor, train_loader, val_loader, config, logger, args.resume)
    
    # Print all metrics
    logger.info("="*60)
    logger.info("FINAL TRAINING RESULTS")
    logger.info("="*60)
    logger.info(f"Best MAE: {results.get('best_mae', 'N/A'):.2f}%")
    
    # Load best checkpoint metrics for detailed results
    best_checkpoint = os.path.join(config.checkpoint_dir, "best", "metrics.json")
    if os.path.exists(best_checkpoint):
        with open(best_checkpoint, 'r') as f:
            best_metrics = json.load(f)
        logger.info("\nBest Checkpoint Metrics:")
        for key, value in sorted(best_metrics.items()):
            if isinstance(value, (int, float)):
                if key.startswith("val_mae") or key.startswith("val_rmse"):
                    logger.info(f"  {key}: {value:.2f}%")
                elif key.startswith("val_r2") or key.startswith("val_pearson") or key.startswith("val_spearman"):
                    logger.info(f"  {key}: {value:.4f}")
                elif key.startswith("val_within"):
                    logger.info(f"  {key}: {value:.1f}%")
                else:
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
