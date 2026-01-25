# ZSL GPU Metrics Comparison Tables

This document provides comparison tables for all Zero-Shot Learning metrics extracted from JSON files.

## Directory Structure

```
BASELINE_ZSL_QWEN/
├── image_zsl.py
├── text_zsl.py
├── video_zsl.py
├── extract_metrics.py          # Script to extract metrics from JSON files
├── METRICS_COMPARISON.md       # This document
├── metrics_comparison.json      # Extracted metrics (generated)
├── requirements/
│   ├── requirements_image_zsl.yml
│   ├── requirements_text_zsl.yml
│   └── requirements_video_zsl.yml
├── slurm/
│   ├── job_image_zsl.slurm
│   ├── job_text_zsl.slurm
│   └── job_video_zsl.slurm
├── tests/
│   ├── test_image_zsl.py
│   ├── test_text_zsl.py
│   └── test_video_zsl.py
└── outputs/
    ├── image_zsl/
    │   ├── datasets/
    │   ├── results/
    │   │   ├── all_results.json
    │   │   └── {model}_results.json
    │   └── logs/
    ├── text_zsl/
    │   ├── datasets/
    │   ├── results/
    │   │   ├── all_results.json
    │   │   └── {model}_results.json
    │   └── logs/
    └── video_zsl/
        ├── datasets/
        ├── results/
        │   ├── all_results.json
        │   └── {model}_results.json
        └── logs/
```

## Metrics Comparison

### 1. Primary Metrics Comparison

| Task | Primary Metric | Value | Description |
|------|---------------|-------|-------------|
| **Image ZSL** | macro_f1 | - | Macro-averaged F1 score |
| **Text ZSL** | f1 | - | F1 score |
| **Video ZSL** | mae | - | Mean Absolute Error (%) |

### 2. Image ZSL Metrics (Multi-label Classification)

| Metric | Value | Description |
|--------|-------|-------------|
| macro_f1 | - | Macro-averaged F1 score |
| micro_f1 | - | Micro-averaged F1 score |
| hamming_loss | - | Hamming loss (lower is better) |
| exact_match | - | Exact match accuracy |
| f1_{condition} | - | Per-class F1 scores |
| best_model | - | Best performing model |

### 3. Text ZSL Metrics (Binary Classification)

| Metric | Value | Description |
|--------|-------|-------------|
| accuracy | - | Classification accuracy |
| precision | - | Precision score |
| recall | - | Recall score |
| f1 | - | F1 score |
| specificity | - | Specificity (true negative rate) |
| auc_roc | - | AUC-ROC score (if available) |
| tn, fp, fn, tp | - | Confusion matrix values |
| best_model | - | Best performing model |

### 4. Video ZSL Metrics (Regression)

| Metric | Value | Description |
|--------|-------|-------------|
| mae | - | Mean Absolute Error (%) |
| rmse | - | Root Mean Squared Error (%) |
| r2 | - | R² coefficient |
| pearson_r | - | Pearson correlation |
| spearman_r | - | Spearman correlation |
| within_5_pct | - | % predictions within 5% |
| within_10_pct | - | % predictions within 10% |
| best_model | - | Best performing model |

## Usage

To extract and compare metrics from JSON files:

```bash
python extract_metrics.py
```

This will:
1. Read JSON files from `outputs/*/results/` directories
2. Extract metrics from all_results.json or individual model results
3. Display comparison tables
4. Save results to `metrics_comparison.json`

## Model Comparison

When using `--all-models` flag, the script evaluates multiple models and saves results to `all_results.json`. The extract_metrics.py script automatically finds the best performing model for each task.
