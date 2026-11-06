"""Deterministic chat generation, optionally with steering vectors applied."""

from contextlib import nullcontext

import torch

from .hooks import Add, intervene
from .models import input_device


def chat_text(tok, prompt: str) -> str:
    """Render one user turn with the model's chat template and generation prompt."""
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts: list, vectors: dict = None, strength: float = 1.0,
             max_new_tokens: int = 1024, batch_size: int = 8, edits: dict = None,
             prompt: str = "all", steps: int = None, fade: int = 0, floor: float = 0.0,
             release=None) -> list:
    """Greedy decoding of `prompts`; returns the generated text for each.

    `vectors` maps layer index -> steering vector added with `strength`. For other
    interventions pass `edits` (layer index -> callable) instead. `prompt`, `steps`, `fade`
    and `floor` set the schedule (see `steer.hooks.intervene`). `release` is an optional
    `steer.hooks.LoopRelease` that lifts the edit from sequences caught repeating themselves;
    after the call its `released` attribute holds how many sequences it acted on.
    """
    if vectors and edits:
        raise ValueError("pass either vectors or edits, not both")
    if vectors:
        edits = {idx: Add(vec, strength) for idx, vec in vectors.items()}
    outputs = []
    if release is not None:
        release.released = 0
    for i in range(0, len(prompts), batch_size):
        texts = [chat_text(tok, p) for p in prompts[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(input_device(model))
        extra = {}
        if release is not None and edits:
            release.reset()
            release.pad_token_id = tok.pad_token_id
            extra["logits_processor"] = [release]
        ctx = intervene(model, edits, prompt, steps, fade, floor,
                        release.row_weights if extra else None) if edits else nullcontext()
        with ctx:
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, **extra)
        if extra and release.fired is not None:
            release.released += int(release.fired.sum())
        outputs += [t.strip() for t in
                    tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return outputs
