"""Loading the models used in the shared task."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "tiny-aya": "CohereLabs/tiny-aya-global",
}


def resolve(name: str) -> str:
    """Accept a short alias ('llama', 'tiny-aya') or a full Hugging Face id."""
    return MODELS.get(name, name)


def load(name: str, dtype: str = "float16", device_map: str = "auto"):
    """Load (model, tokenizer). `device_map='auto'` shards across visible GPUs."""
    model_id = resolve(name)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"  # generation needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=getattr(torch, dtype), device_map=device_map)
    return model.eval(), tok


def input_device(model) -> torch.device:
    """Device that input ids must be on (first shard when the model is split)."""
    return model.get_input_embeddings().weight.device
