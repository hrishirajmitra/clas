"""The loss that scripts/train_vector.py fits a correction vector with, on a tiny random Llama."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tv():
    spec = importlib.util.spec_from_file_location("train_vector", ROOT / "scripts" / "train_vector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_model():
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).eval()
    return model.requires_grad_(False)


TOK = SimpleNamespace(pad_token_id=0)


def test_loss_with_no_edit_is_the_reply_cross_entropy(tv, tiny_model):
    prompt, reply = [5, 6, 7, 8], [9, 10, 11]
    loss = tv.batch_loss(tiny_model, TOK, 1, torch.zeros(16), [(prompt, reply)])
    with torch.no_grad():
        logits = tiny_model(torch.tensor([prompt + reply])).logits[0]
    # Positions 3, 4, 5 predict the reply tokens.
    expected = torch.nn.functional.cross_entropy(logits[3:6].float(), torch.tensor(reply))
    assert torch.allclose(loss, expected, atol=1e-5)


def test_padding_does_not_change_the_loss(tv, tiny_model):
    a, b = ([5, 6, 7], [9, 10]), ([5, 6, 7, 8, 12], [9, 10, 11, 13])
    alone = tv.batch_loss(tiny_model, TOK, 1, torch.zeros(16), [a])
    with torch.no_grad():
        both = tv.batch_loss(tiny_model, TOK, 1, torch.zeros(16), [a, b])
        other = tv.batch_loss(tiny_model, TOK, 1, torch.zeros(16), [b])
    # The batch loss averages over all reply tokens: 2 from a, 4 from b.
    assert torch.allclose(both, (2 * alone + 4 * other) / 6, atol=1e-5)


def test_gradient_steps_on_the_vector_lower_the_loss(tv, tiny_model):
    pair = ([5, 6, 7, 8], [9, 10, 11, 12])
    u = torch.zeros(16, requires_grad=True)
    opt = torch.optim.Adam([u], lr=0.1)
    start = tv.batch_loss(tiny_model, TOK, 1, u, [pair]).item()
    for _ in range(30):
        opt.zero_grad()
        tv.batch_loss(tiny_model, TOK, 1, u, [pair]).backward()
        opt.step()
    assert tv.batch_loss(tiny_model, TOK, 1, u, [pair]).item() < start - 0.1
    assert all(p.grad is None for p in tiny_model.parameters())  # the weights never change


def test_edits_at_several_layers_add_up(tv, tiny_model):
    from steer.fit import reply_loss
    pair = ([5, 6, 7, 8], [9, 10, 11])
    torch.manual_seed(1)
    v = torch.randn(16)
    with torch.no_grad():
        one = reply_loss(tiny_model, TOK, {1: v}, [pair])
        # A zero edit elsewhere changes nothing; the same edit at another layer does.
        assert torch.allclose(reply_loss(tiny_model, TOK, {0: torch.zeros(16), 1: v}, [pair]), one)
        assert torch.allclose(tv.batch_loss(tiny_model, TOK, 1, v, [pair]), one)
        assert not torch.allclose(reply_loss(tiny_model, TOK, {0: v}, [pair]), one)
    # The gradient reaches a vector at an early layer through a fixed edit at a later one.
    u = torch.zeros(16, requires_grad=True)
    reply_loss(tiny_model, TOK, {0: u, 2: v}, [pair]).backward()
    assert u.grad is not None and u.grad.abs().sum() > 0
