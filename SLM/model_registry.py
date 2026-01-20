#!/usr/bin/env python3
"""
=============================================================================
SLM MODEL REGISTRY
=============================================================================
Central registry of all supported Small Language Models and Vision-Language Models.
"""

# =============================================================================
# TEXT MODELS (SLMs)
# =============================================================================

TEXT_MODELS = {
    # Qwen Family
    "qwen2.5-1.5b": {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "type": "text",
        "size": "1.5B",
        "context": 32768,
        "recommended_lora_r": 16,
        "recommended_lora_alpha": 32,
    },
    "qwen2.5-3b": {
        "name": "Qwen/Qwen2.5-3B-Instruct",
        "type": "text",
        "size": "3B",
        "context": 32768,
        "recommended_lora_r": 32,
        "recommended_lora_alpha": 64,
    },
    "qwen2.5-7b": {
        "name": "Qwen/Qwen2.5-7B-Instruct",
        "type": "text",
        "size": "7B",
        "context": 32768,
        "recommended_lora_r": 32,
        "recommended_lora_alpha": 64,
    },
    
    # Microsoft Phi
    "phi-3.5-mini": {
        "name": "microsoft/Phi-3.5-mini-instruct",
        "type": "text",
        "size": "3.8B",
        "context": 128000,
        "recommended_lora_r": 32,
        "recommended_lora_alpha": 64,
    },
    
    # Google Gemma
    "gemma-2-2b": {
        "name": "google/gemma-2-2b-it",
        "type": "text",
        "size": "2B",
        "context": 8192,
        "recommended_lora_r": 16,
        "recommended_lora_alpha": 32,
    },
    
    # Meta Llama
    "llama-3.2-3b": {
        "name": "meta-llama/Llama-3.2-3B-Instruct",
        "type": "text",
        "size": "3B",
        "context": 8192,
        "recommended_lora_r": 32,
        "recommended_lora_alpha": 64,
    },
    
    # Mistral
    "mistral-7b": {
        "name": "mistralai/Mistral-7B-Instruct-v0.3",
        "type": "text",
        "size": "7B",
        "context": 32768,
        "recommended_lora_r": 32,
        "recommended_lora_alpha": 64,
    },
}

# =============================================================================
# VISION-LANGUAGE MODELS (VLMs)
# =============================================================================

VISION_MODELS = {
    "qwen2-vl-2b": {
        "name": "Qwen/Qwen2-VL-2B-Instruct",
        "type": "vision",
        "size": "2B",
        "image_size": 512,
        "recommended_lora_r": 16,
        "recommended_lora_alpha": 32,
    },
    "qwen2-vl-7b": {
        "name": "Qwen/Qwen2-VL-7B-Instruct",
        "type": "vision",
        "size": "7B",
        "image_size": 512,
        "recommended_lora_r": 32,
        "recommended_lora_alpha": 64,
    },
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_model_info(model_key: str) -> dict:
    """Get model info by key"""
    if model_key in TEXT_MODELS:
        return TEXT_MODELS[model_key]
    if model_key in VISION_MODELS:
        return VISION_MODELS[model_key]
    raise ValueError(f"Unknown model: {model_key}")


def get_model_name(model_key: str) -> str:
    """Get HuggingFace model name"""
    return get_model_info(model_key)["name"]


def list_text_models() -> list:
    """List all text model keys"""
    return list(TEXT_MODELS.keys())


def list_vision_models() -> list:
    """List all vision model keys"""
    return list(VISION_MODELS.keys())


def list_all_models() -> list:
    """List all model keys"""
    return list_text_models() + list_vision_models()


if __name__ == "__main__":
    print("TEXT MODELS:")
    for key, info in TEXT_MODELS.items():
        print(f"  {key}: {info['name']} ({info['size']})")
    
    print("\nVISION MODELS:")
    for key, info in VISION_MODELS.items():
        print(f"  {key}: {info['name']} ({info['size']})")
