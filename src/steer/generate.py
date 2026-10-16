"""Deterministic chat generation, optionally with steering vectors applied."""

from contextlib import nullcontext

import torch

from .hooks import steer
from .models import input_device


def chat_text(tok, prompt: str) -> str:
    """Render one user turn with the model's chat template and generation prompt."""
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts: list, vectors: dict = None, strength: float = 1.0,
             max_new_tokens: int = 1024, batch_size: int = 8) -> list:
    """Greedy decoding of `prompts`; returns the generated text for each.

    `vectors` maps layer index -> steering vector (see `steer.hooks.steer`).
    """
    outputs = []
    for i in range(0, len(prompts), batch_size):
        texts = [chat_text(tok, p) for p in prompts[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(input_device(model))
        ctx = steer(model, vectors, strength) if vectors else nullcontext()
        with ctx:
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        outputs += [t.strip() for t in
                    tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return outputs
