"""Per-language mean activations and difference-of-means steering vectors."""

import torch

from .hooks import decoder_layers
from .models import input_device


@torch.no_grad()
def layer_sums(model, input_ids, attention_mask):
    """Sum of each layer's output hidden state over non-pad tokens.

    Returns (sums, count): sums has shape (n_layers, hidden), float32 on CPU,
    and count is the number of non-pad tokens that contributed.
    """
    layers = decoder_layers(model)
    mask = attention_mask.bool()
    sums = [None] * len(layers)
    handles = []

    def make_hook(idx):
        def hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            m = mask.to(hidden.device)
            sums[idx] = hidden[m].float().sum(dim=0).cpu()
        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(idx)))
    try:
        model(input_ids=input_ids.to(input_device(model)),
              attention_mask=attention_mask.to(input_device(model)))
    finally:
        for h in handles:
            h.remove()
    return torch.stack(sums), int(mask.sum())


def mean_activations(model, tok, texts: list, batch_size: int = 16,
                     max_length: int = 128) -> torch.Tensor:
    """Mean residual-stream activation per layer over all tokens of `texts`.

    Returns a (n_layers, hidden) float32 tensor.
    """
    total, count = None, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_length)
        sums, n = layer_sums(model, enc["input_ids"], enc["attention_mask"])
        total = sums if total is None else total + sums
        count += n
    return total / count


def diffmean(means: dict, src: str, tgt: str) -> dict:
    """Steering vectors that move activations from `src` toward `tgt`.

    `means` maps language code -> (n_layers, hidden) mean activations.
    Returns {layer_index: vector}.
    """
    delta = means[tgt] - means[src]
    return {i: delta[i] for i in range(delta.shape[0])}


def language_subspace(means: dict, layer: int, rank: int = None):
    """Orthonormal basis of the directions along which the language means differ at `layer`.

    Returns (basis, centre): basis is (k, hidden) with orthonormal rows ordered by variance
    explained, centre is the mean of the language means. k is at most len(means) - 1.
    """
    codes = sorted(means)
    stack = torch.stack([means[c][layer] for c in codes]).double()
    centre = stack.mean(dim=0)
    _, sing, vt = torch.linalg.svd(stack - centre, full_matrices=False)
    keep = int((sing > sing[0] * 1e-6).sum())
    keep = min(keep, len(codes) - 1, rank or keep)
    return vt[:keep].float(), centre.float()


def clamp_target(means: dict, tgt: str, layer: int, basis: torch.Tensor,
                 centre: torch.Tensor) -> torch.Tensor:
    """Coordinates of the target language's mean inside the language subspace."""
    return (means[tgt][layer] - centre) @ basis.T
