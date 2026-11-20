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
    With `raise_only` a coordinate is only ever increased: a state at or beyond the target
    is left alone, so the edit acts as a gate that closes once the target is reached.
    """

    def __init__(self, basis: torch.Tensor, centre: torch.Tensor, target: torch.Tensor,
                 strength: float = 1.0, raise_only: bool = False):
        self.basis, self.centre, self.target, self.strength = basis, centre, target, strength
        self.raise_only = raise_only

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        kw = dict(device=hidden.device, dtype=hidden.dtype)
        basis, centre, target = self.basis.to(**kw), self.centre.to(**kw), self.target.to(**kw)
        gap = target - (hidden - centre) @ basis.T
        if self.raise_only:
            gap = gap.clamp(min=0)
        return hidden + self.strength * (gap @ basis)


class Sparse:
    """Move a few fixed coordinates of h toward given values; leave every other one alone.

    h[d] -> h[d] + strength * (values[d] - h[d]) for d in `dims`; with strength 1 those
    coordinates are overwritten. Used with the K coordinates where the target and source
    language means differ most (Zhong et al., arXiv 2510.07213).
    """

    def __init__(self, dims: torch.Tensor, values: torch.Tensor, strength: float = 1.0):
        self.dims, self.values, self.strength = dims, values, strength

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        dims = self.dims.to(hidden.device)
        values = self.values.to(device=hidden.device, dtype=hidden.dtype)
        new = hidden.clone()
        # lerp is exact at the ends: strength 1 overwrites with the values themselves.
        new[..., dims] = torch.lerp(hidden[..., dims], values.expand_as(hidden[..., dims]),
                                    self.strength)
        return new


def sparse(source_mean: torch.Tensor, target_mean: torch.Tensor, k: int,
           strength: float = 1.0) -> Sparse:
    """A `Sparse` edit on the k coordinates where the two means differ most."""
    dims = (target_mean.float() - source_mean.float()).abs().topk(k).indices
    return Sparse(dims, target_mean[dims], strength)


def gate(source_mean: torch.Tensor, target_mean: torch.Tensor, strength: float = 1.0) -> Clamp:
    """Closed-loop version of difference-of-means steering for one layer.

    Along the unit direction from the source mean to the target mean, a state is moved up to
    `strength` of the way to the target mean's coordinate and never past it. A state that is
    already as far along as the target mean is not edited, and the edit resumes if a later
    state falls back.
    """
    delta = target_mean - source_mean
    norm = delta.norm()
    return Clamp((delta / norm)[None], source_mean, norm[None], strength, raise_only=True)


class Chain:
    """Several edits on one layer, applied one after the other."""

    def __init__(self, *edits):
        self.edits = edits

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        for edit in self.edits:
            hidden = edit(hidden)
        return hidden


class Early:
    """An edit applied on the prompt pass and the next `steps - 1` passes only.

    It keeps its own count, so it can share a layer (inside a Chain) with an edit on another
    schedule. A pass that carries more than one position is taken to be a new prompt and
    restarts the count; with a cache every later pass carries one new token.
    """

    def __init__(self, edit, steps: int):
        self.edit, self.steps, self.seen = edit, steps, 0

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.dim() == 3 and hidden.shape[1] > 1:
            self.seen = 0
        self.seen += 1
        return self.edit(hidden) if self.seen <= self.steps else hidden


class FromLast:
    """An edit that spares every prompt position except the last.

    On a pass that carries more than one position (the prompt) only the final position is
    edited; each later pass carries one new token and is edited in full. The question's own
    positions keep their unedited states, so the push shapes the reply without changing how
    the question itself is read. Wrap it in `Early`, not the other way round, to limit its
    duration.
    """

    def __init__(self, edit):
        self.edit = edit

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.dim() == 3 and hidden.shape[1] > 1:
            new = hidden.clone()
            new[:, -1:] = self.edit(hidden[:, -1:])
            return new
        return self.edit(hidden)


class KeepNorm:
    """An edit whose result is rescaled, position by position, to the norm of its input.

    The push changes the direction of the state only. A large addition otherwise also inflates
    the state's norm, which later layers read as an unusual state and which can cost fluency.
    """

    def __init__(self, edit):
        self.edit = edit

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        new = self.edit(hidden)
        scale = hidden.float().norm(dim=-1, keepdim=True) \
            / new.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return new * scale.to(new.dtype)


def _apply(output, edit, last_only: bool, weight: float = 1.0):
    hidden = output[0] if isinstance(output, tuple) else output
    if last_only:
        new = hidden.clone()
        new[:, -1] = edit(hidden[:, -1])
    else:
        new = edit(hidden)
    if torch.is_tensor(weight):  # one weight per sequence in the batch
        weight = weight.to(device=hidden.device, dtype=hidden.dtype)[:, None, None]
        new = hidden + weight * (new - hidden)
    elif weight != 1.0:
        new = hidden + weight * (new - hidden)
    return (new,) + output[1:] if isinstance(output, tuple) else new


def schedule_weight(step: int, steps: int = None, fade: int = 0, floor: float = 0.0) -> float:
    """Fraction of the edit applied at forward pass `step` (0 is the prompt pass).

    The first `steps` passes get the full edit. Over the next `fade` passes the weight falls
    linearly, and from then on it stays at `floor`. `steps=None` means full strength throughout.
    """
    if steps is None or step < steps:
        return 1.0
    if step - steps < fade:
        return 1.0 - (1.0 - floor) * (step - steps + 1) / (fade + 1)
    return floor


class LoopRelease:
    """Lift the edit from a sequence while its generated text is repeating itself.

    Used as a logits processor that never changes the scores: it only reads the token ids.
    When the last `window` generated tokens of a sequence equal the stretch `p` tokens earlier
    for some `p` up to `max_period`, that sequence's edit is scaled by `scale` for the next
    `hold` forward passes; the count restarts while the repetition lasts. `row_weights()`
    gives the current per-sequence factors to `intervene`.
    """

    def __init__(self, scale: float = 0.0, hold: int = 64, window: int = 16,
                 max_period: int = 48, pad_token_id: int = None):
        self.scale, self.hold, self.window, self.max_period = scale, hold, window, max_period
        self.pad_token_id = pad_token_id  # finished sequences are padded, which is not a loop
        self.reset()

    def reset(self) -> None:
        self.prompt_len, self.remaining, self.fired = None, None, None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.prompt_len is None:
            self.prompt_len = input_ids.shape[1]  # the first call comes before any new token
            self.remaining = torch.zeros(input_ids.shape[0], dtype=torch.long)
            self.fired = torch.zeros(input_ids.shape[0], dtype=torch.bool)
        generated = input_ids[:, self.prompt_len:]
        tail = generated[:, -self.window:]
        looping = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for period in range(1, min(self.max_period, generated.shape[1] - self.window) + 1):
            looping |= (tail == generated[:, -self.window - period:-period]).all(dim=1)
        if self.pad_token_id is not None:
            looping &= input_ids[:, -1] != self.pad_token_id
        looping = looping.cpu()
        self.remaining = torch.where(looping, torch.full_like(self.remaining, self.hold),
                                     (self.remaining - 1).clamp(min=0))
        self.fired |= looping
        return scores

    def row_weights(self):
        """Per-sequence factor for the next forward pass, or None before generation starts."""
        if self.remaining is None or not bool((self.remaining > 0).any()):
            return None
        ones = torch.ones(self.remaining.shape[0])
        return torch.where(self.remaining > 0, self.scale * ones, ones)


@contextmanager
def intervene(model, edits: dict, prompt: str = "all", steps: int = None,
              fade: int = 0, floor: float = 0.0, row_weights=None):
    """Apply `edits[layer]` (a callable hidden -> hidden) to each listed layer's output.

    The schedule assumes one cached generation per context: the first forward pass carries
    the whole prompt and every later pass carries one new token.
      prompt: "all" edits every prompt position, "last" only the final one (the position
              that predicts the first generated token), "none" leaves the prompt pass alone.
      steps:  number of forward passes that get the full edit (the prompt pass counts as the
              first); None edits every pass.
      fade:   after `steps`, number of passes over which the edit shrinks linearly.
      floor:  fraction of the edit that remains once the fade is over (0 switches it off).
      row_weights: optional callable giving one extra factor per sequence for the coming pass
              (or None for no change), e.g. `LoopRelease.row_weights`.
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
            weight = schedule_weight(step, steps, fade, floor)
            if weight == 0.0 or (step == 0 and prompt == "none"):
                return out
            rows = row_weights() if row_weights is not None and step > 0 else None
            if rows is not None:
                weight = weight * rows
            return _apply(out, edit, last_only=(step == 0 and prompt == "last"), weight=weight)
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
