"""The loss that fitted steering vectors are trained on: the model's cross-entropy on a reply
it should write, with fixed additions to the residual stream of some layers. Only the additions
carry a gradient; the weights never change (scripts/train_vector.py, scripts/train_refusal.py).
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .generate import chat_text
from .hooks import decoder_layers
from .models import input_device


def encode(tok, prompt: str, reply: str):
    """Prompt ids and reply ids (with the template's end-of-turn tokens) for one pair."""
    head = chat_text(tok, prompt)
    full = tok.apply_chat_template([{"role": "user", "content": prompt},
                                    {"role": "assistant", "content": reply}], tokenize=False)
    if not full.startswith(head):
        raise ValueError("chat template does not extend the generation prompt")
    return (tok(head, add_special_tokens=False)["input_ids"],
            tok(full[len(head):], add_special_tokens=False)["input_ids"])


def reply_loss(model, tok, edits: dict, batch):
    """Mean cross-entropy on the reply tokens of `batch` ([(prompt ids, reply ids)]) with
    edits[layer] (a vector) added to that layer's output at every position."""
    ids, mask, labels = [], [], []
    width = max(len(p) + len(r) for p, r in batch)
    for p, r in batch:
        seq = p + r
        pad = width - len(seq)
        ids.append(seq + [tok.pad_token_id] * pad)
        mask.append([1] * len(seq) + [0] * pad)
        labels.append([-100] * len(p) + r + [-100] * pad)
    dev = input_device(model)
    ids, mask = torch.tensor(ids, device=dev), torch.tensor(mask, device=dev)
    labels = torch.tensor(labels)

    def hook_for(edit):
        def hook(_mod, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            hidden = hidden + edit.to(device=hidden.device, dtype=hidden.dtype)
            return (hidden,) + out[1:] if isinstance(out, tuple) else hidden
        return hook

    layers = decoder_layers(model)
    handles = [layers[l].register_forward_hook(hook_for(e)) for l, e in edits.items()]
    try:
        # The 2080 Ti cards cannot run the FlashAttention kernel, which PyTorch sometimes picks
        # for unpadded inputs; the other two kernels give the same result.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
    finally:
        for h in handles:
            h.remove()
    # Position t predicts token t + 1: score only the reply tokens.
    tgt = labels[:, 1:]
    keep = (tgt != -100).nonzero(as_tuple=True)
    h = hidden[:, :-1][keep[0].to(hidden.device), keep[1].to(hidden.device)]
    logits = model.lm_head(h.to(model.lm_head.weight.device)).float()
    logits = logits * getattr(model, "logit_scale", 1.0)  # Cohere models scale their logits
    return torch.nn.functional.cross_entropy(logits, tgt[keep].to(logits.device))
