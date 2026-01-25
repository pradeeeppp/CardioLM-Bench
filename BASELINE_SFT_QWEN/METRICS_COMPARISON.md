# GPU Metrics Comparison Tables

This document provides comparison tables for all SFT training metrics extracted from JSON files.

## Directory Structure

```
BASELINE_SFT_QWEN/
├── image_sft.py
├── text_sft.py
├── video_sft.py
├── extract_metrics.py          # Script to extract metrics from JSON files
├── METRICS_COMPARISON.md       # This document
├── metrics_comparison.json      # Extracted metrics (generated)
├── requirements/
│   ├── requirements_image_sft.yml
│   ├── requirements_text_sft.yml
│   └── requirements_video_sft.yml
├── slurm/
│   ├── job_image_sft.slurm
│   ├── job_text_sft.slurm
│   └── job_video_sft.slurm
├── tests/
│   ├── test_image_sft.py
│   ├── test_text_sft.py
│   └── test_video_sft.py
└── outputs/
    ├── image_sft/
    │   ├── datasets/
    │   ├── checkpoints/
    │   │   ├── epoch_1/
    │   │   │   └── metrics.json
    │   │   ├── epoch_2/
    │   │   │   └── metrics.json
    │   │   └── best/
    │   │       └── metrics.json
    │   ├── results/
    │   │   └── results.json
    │   └── logs/
    ├── text_sft/
    │   ├── datasets/
    │   ├── checkpoints/
    │   │   ├── epoch_1/
    │   │   │   └── metrics.json
    │   │   └── best/
    │   │       └── metrics.json
    │   ├── results/
    │   │   └── final_results.json
    │   └── logs/
    └── video_sft/
        ├── datasets/
        ├── checkpoints/
        │   ├── epoch_1/
        │   │   └── metrics.json
        │   └── best/
        │       └── metrics.json
        ├── results/
        │   └── results.json
        └── logs/
```

## Metrics Comparison

### 1. Primary Metrics Comparison

| Task | Primary Metric | Value | Target | Status |
|------|---------------|-------|-------|--------|
| **Image SFT** | val_macro_f1 | - | >0.70 | - |
| **Text SFT** | val_f1 | - | >0.77 | - |
| **Video SFT** | val_mae | - | <10.0 | - |

### 2. Image SFT Metrics (Multi-label Classification)

| Metric | Value | Description |
|--------|-------|-------------|
| val_loss | - | Validation loss |
| val_macro_f1 | - | Macro-averaged F1 score |
| val_micro_f1 | - | Micro-averaged F1 score |
| val_hamming_loss | - | Hamming loss (lower is better) |
| val_exact_match | - | Exact match accuracy |
| best_metric | - | Best validation metric |

### 3. Text SFT Metrics (Binary Classification)

| Metric | Value | Description |
|--------|-------|-------------|
| val_loss | - | Validation loss |
| val_accuracy | - | Classification accuracy |
| val_precision | - | Precision score |
| val_recall | - | Recall score |
| val_f1 | - | F1 score |
| val_specificity | - | Specificity (true negative rate) |
| val_auc_roc | - | AUC-ROC score |
| test_accuracy | - | Test set accuracy |
| test_precision | - | Test set precision |
| test_recall | - | Test set recall |
| test_f1 | - | Test set F1 |
| best_metric | - | Best validation metric |

### 4. Video SFT Metrics (Regression)

| Metric | Value | Description |
|--------|-------|-------------|
| val_loss | - | Validation loss |
| val_mae | - | Mean Absolute Error (%) |
| val_rmse | - | Root Mean Squared Error (%) |
| val_r2 | - | R² coefficient |
| val_pearson_r | - | Pearson correlation |
| val_spearman_r | - | Spearman correlation |
| val_within_5_pct | - | % predictions within 5% |
| val_within_10_pct | - | % predictions within 10% |
| best_mae | - | Best MAE achieved |

## Usage

To extract and compare metrics from JSON files:

```bash
python extract_metrics.py
```

This will:
1. Read JSON files from `outputs/*/results/` directories
2. Extract metrics from checkpoint JSON files
3. Display comparison tables
4. Save results to `metrics_comparison.json`

## Training Configuration Comparison

| Configuration | Image SFT | Text SFT | Video SFT |
|---------------|-----------|----------|-----------|
| **Model** | Qwen2-VL-2B/7B | Qwen2.5-3B/7B | Qwen2-VL-2B/7B |
| **Batch Size** | 4 | 8 | 4 |
| **Gradient Accumulation** | 8 | 4 | 8 |
| **Effective Batch Size** | 32 | 32 | 32 |
| **Learning Rate** | 5e-5 | 5e-5 | 5e-5 |
| **LoRA r** | 32 | 32 | 32 |
| **LoRA alpha** | 64 | 64 | 64 |
| **Epochs** | 10 | 10 | 10 |
| **Early Stopping Patience** | 3 | 3 | 3 |
| **4-bit Quantization** | ✅ | ✅ | ✅ |
| **Mixed Precision** | ✅ | ✅ | ✅ |

## GPU Resource Requirements

| Resource | Image SFT | Text SFT | Video SFT |
|----------|-----------|----------|-----------|
| **Estimated VRAM** | ~8-10 GB | ~6-8 GB | ~10-12 GB |
| **Model Size** | ~2B params | ~3B params | ~2B params |
| **Batch Processing** | 4 images | 8 texts | 4 videos |
