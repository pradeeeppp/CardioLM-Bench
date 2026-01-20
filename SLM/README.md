# SLM - Small Language Model Comparison Scripts

## Overview

This folder contains scripts for comparing multiple SLMs and VLMs across different tasks.

## Supported Models

### Text Models (SLMs)
| Key | Model | Size |
|-----|-------|------|
| qwen2.5-1.5b | Qwen/Qwen2.5-1.5B-Instruct | 1.5B |
| qwen2.5-3b | Qwen/Qwen2.5-3B-Instruct | 3B |
| qwen2.5-7b | Qwen/Qwen2.5-7B-Instruct | 7B |
| phi-3.5-mini | microsoft/Phi-3.5-mini-instruct | 3.8B |
| gemma-2-2b | google/gemma-2-2b-it | 2B |
| llama-3.2-3b | meta-llama/Llama-3.2-3B-Instruct | 3B |
| mistral-7b | mistralai/Mistral-7B-Instruct-v0.3 | 7B |

### Vision Models (VLMs)
| Key | Model | Size |
|-----|-------|------|
| qwen2-vl-2b | Qwen/Qwen2-VL-2B-Instruct | 2B |
| qwen2-vl-7b | Qwen/Qwen2-VL-7B-Instruct | 7B |

## Usage

### Compare All Models on a Task

```bash
# Text SFT comparison
python compare_all_models.py --task text-sft --data /path/to/framingham.csv --epochs 10

# Text ZSL comparison
python compare_all_models.py --task text-zsl --data /path/to/framingham.csv --max-samples 500

# Image SFT comparison
python compare_all_models.py --task image-sft --data /path/to/Data_Entry.csv --image-dir /path/to/images

# Video ZSL comparison
python compare_all_models.py --task video-zsl --data /path/to/FileList.csv --video-dir /path/to/Videos
```

### Get Model Info

```python
from model_registry import get_model_info, list_all_models

# List all models
print(list_all_models())

# Get specific model info
info = get_model_info("qwen2.5-3b")
print(info)
```

## Output

Results are saved to the output directory:
- `comparison_report.md` - Formatted report
- `raw_results.json` - Raw JSON results
- `{model_key}/` - Per-model outputs
