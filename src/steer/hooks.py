"""Residual-stream steering via forward hooks on decoder layers."""

from contextlib import contextmanager

import torch


def decoder_layers(model) -> torch.nn.ModuleList:
    """Return the list of transformer blocks of a Hugging Face causal LM."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(f"cannot find decoder layers on {type(model).__name__}")
    return layers


def _add_to_hidden(output, delta: torch.Tensor):
    """Add `delta` to the hidden-state part of a decoder layer's output."""
    if isinstance(output, tuple):
        hidden = output[0]
        return (hidden + delta.to(device=hidden.device, dtype=hidden.dtype),) + output[1:]
    return output + delta.to(device=output.device, dtype=output.dtype)


@contextmanager
def steer(model, vectors: dict, strength: float = 1.0):
    """Add `strength * vectors[layer]` to the output of each listed layer.

    `vectors` maps layer index -> tensor of shape (hidden_size,). The vector is
    added at every position, including the prompt and each generated token.
    Hooks are always removed on exit, even if generation raises.
    """
    layers = decoder_layers(model)
    handles = []
    try:
        for idx, vec in vectors.items():
            delta = strength * vec
            handles.append(layers[idx].register_forward_hook(
                lambda _mod, _inp, out, d=delta: _add_to_hidden(out, d)))
        yield
    finally:
        for h in handles:
            h.remove()
