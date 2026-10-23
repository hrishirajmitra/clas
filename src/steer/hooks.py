"""Residual-stream interventions via forward hooks on decoder layers."""

from contextlib import contextmanager

import torch


def decoder_layers(model) -> torch.nn.ModuleList:
    """Return the list of transformer blocks of a Hugging Face causal LM."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(f"cannot find decoder layers on {type(model).__name__}")
    return layers


class Add:
    """h -> h + strength * vector."""

    def __init__(self, vector: torch.Tensor, strength: float = 1.0):
        self.delta = strength * vector

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.delta.to(device=hidden.device, dtype=hidden.dtype)


class Clamp:
    """Move the component of h inside a subspace toward fixed target coordinates.

    `basis` is (k, hidden) with orthonormal rows, `centre` is (hidden,), and `target` holds
    the k target coordinates. With strength 1 the coordinates of `h - centre` in the subspace
    are replaced by `target`; the part of h orthogonal to the subspace is never touched.
    Unlike addition, a state that already sits at the target is left unchanged.
    """

    def __init__(self, basis: torch.Tensor, centre: torch.Tensor, target: torch.Tensor,
                 strength: float = 1.0):
        self.basis, self.centre, self.target, self.strength = basis, centre, target, strength

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        kw = dict(device=hidden.device, dtype=hidden.dtype)
        basis, centre, target = self.basis.to(**kw), self.centre.to(**kw), self.target.to(**kw)
        coords = (hidden - centre) @ basis.T
        return hidden + self.strength * ((target - coords) @ basis)


def _apply(output, edit, last_only: bool):
    hidden = output[0] if isinstance(output, tuple) else output
    if last_only:
        new = hidden.clone()
        new[:, -1] = edit(hidden[:, -1])
    else:
        new = edit(hidden)
    return (new,) + output[1:] if isinstance(output, tuple) else new


@contextmanager
def intervene(model, edits: dict, prompt: str = "all", steps: int = None):
    """Apply `edits[layer]` (a callable hidden -> hidden) to each listed layer's output.

    The schedule assumes one cached generation per context: the first forward pass carries
    the whole prompt and every later pass carries one new token.
      prompt: "all" edits every prompt position, "last" only the final one (the position
              that predicts the first generated token), "none" leaves the prompt pass alone.
      steps:  number of forward passes that are edited (the prompt pass counts as the first);
              None edits every pass.
    Hooks are always removed on exit, even if generation raises.
    """
    if prompt not in ("all", "last", "none"):
        raise ValueError(f"unknown prompt mode {prompt!r}")
    layers = decoder_layers(model)
    handles = []

    def make_hook(edit):
        calls = 0

        def hook(_mod, _inp, out):
            nonlocal calls
            step, calls = calls, calls + 1
            if steps is not None and step >= steps:
                return out
            if step == 0 and prompt == "none":
                return out
            return _apply(out, edit, last_only=(step == 0 and prompt == "last"))
        return hook

    try:
        for idx, edit in edits.items():
            handles.append(layers[idx].register_forward_hook(make_hook(edit)))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def steer(model, vectors: dict, strength: float = 1.0):
    """Add `strength * vectors[layer]` to each listed layer's output at every position."""
    with intervene(model, {idx: Add(vec, strength) for idx, vec in vectors.items()}):
        yield
