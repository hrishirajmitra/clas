"""Per-language mean activations and difference-of-means steering vectors."""

import torch

from .hooks import decoder_layers
from .models import input_device


@torch.no_grad()
def layer_sums(model, input_ids, attention_mask, skip_first: bool = False, counted=None):
    """Sum of each layer's output hidden state over non-pad tokens.

    `counted`, if given, is a boolean mask of the same shape that replaces the attention mask
    when choosing which tokens enter the sum (the model still attends to every real token).

    Returns (sums, count): sums has shape (n_layers, hidden), float32 on CPU,
    and count is the number of tokens that contributed. With `skip_first` the first
    real token of every sequence (the BOS token) is left out: its state has a very
    different norm from ordinary tokens, and its share of a mean depends on how long
    a language's sentences tokenise.
    """
    layers = decoder_layers(model)
    mask = attention_mask.bool() if counted is None else counted.bool()
    if skip_first:
        first = mask.int().argmax(dim=1)  # index of the first real token (handles either padding side)
        mask = mask.clone()
        mask[torch.arange(mask.shape[0]), first] = False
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
                     max_length: int = 128, skip_first: bool = False) -> torch.Tensor:
    """Mean residual-stream activation per layer over all tokens of `texts`.

    Returns a (n_layers, hidden) float32 tensor.
    """
    total, count = None, 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_length)
        sums, n = layer_sums(model, enc["input_ids"], enc["attention_mask"], skip_first)
        total = sums if total is None else total + sums
        count += n
    return total / count


def mean_answer_activations(model, tok, prompts: list, answers: list, batch_size: int = 16,
                            max_length: int = 128) -> torch.Tensor:
    """Mean activation per layer over the tokens of `answers`, each placed in the assistant
    turn of a chat whose user turn is the matching entry of `prompts`.

    This measures a language where steering is applied: while the model writes a reply, rather
    than on bare text. Prompt and template tokens are attended to but not averaged.
    Returns a (n_layers, hidden) float32 tensor.
    """
    from .generate import chat_text

    rows = []
    for prompt, answer in zip(prompts, answers):
        head = tok(chat_text(tok, prompt), add_special_tokens=False)["input_ids"]
        body = tok(answer, add_special_tokens=False)["input_ids"][:max_length]
        rows.append((head, body))
    total, count = None, 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        width = max(len(h) + len(b) for h, b in batch)
        ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        counted = torch.zeros((len(batch), width), dtype=torch.bool)
        for r, (head, body) in enumerate(batch):
            ids[r, :len(head) + len(body)] = torch.tensor(head + body)
            attention[r, :len(head) + len(body)] = 1
            counted[r, len(head):len(head) + len(body)] = True
        sums, n = layer_sums(model, ids, attention, counted=counted)
        total = sums if total is None else total + sums
        count += n
    return total / count


@torch.no_grad()
def generation_means(model, tok, prompts: list, new_tokens: int = 48,
                     batch_size: int = 8) -> torch.Tensor:
    """Mean activation per layer while the model writes its own reply to each prompt.

    Averages the state at the last prompt position (the one that predicts the first reply
    token) and at every generated token, over greedy replies of `new_tokens` tokens.
    Returns a (n_layers, hidden) float32 tensor.
    """
    from .generate import chat_text

    layers = decoder_layers(model)
    sums = [0.0] * len(layers)
    counts = [0] * len(layers)
    handles = []

    def make_hook(idx):
        def hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            last = hidden[:, -1].float()  # left padding: the last position is always real
            sums[idx] = sums[idx] + last.sum(dim=0).cpu()
            counts[idx] += last.shape[0]
        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(idx)))
    try:
        for i in range(0, len(prompts), batch_size):
            texts = [chat_text(tok, p) for p in prompts[i:i + batch_size]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            model.generate(**enc.to(input_device(model)), do_sample=False,
                           max_new_tokens=new_tokens, pad_token_id=tok.pad_token_id)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([s / c for s, c in zip(sums, counts)])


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
