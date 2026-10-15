import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from steer.hooks import decoder_layers, steer


@pytest.fixture(scope="module")
def tiny_model():
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).eval()


def _logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


def test_zero_vector_is_a_no_op(tiny_model):
    ids = torch.randint(0, 64, (1, 5))
    base = _logits(tiny_model, ids)
    with steer(tiny_model, {1: torch.zeros(16)}):
        steered = _logits(tiny_model, ids)
    assert torch.allclose(base, steered)


def test_nonzero_vector_changes_output(tiny_model):
    ids = torch.randint(0, 64, (1, 5))
    base = _logits(tiny_model, ids)
    with steer(tiny_model, {1: torch.randn(16)}, strength=5.0):
        steered = _logits(tiny_model, ids)
    assert not torch.allclose(base, steered)


def test_hooks_removed_after_exit(tiny_model):
    ids = torch.randint(0, 64, (1, 5))
    base = _logits(tiny_model, ids)
    with steer(tiny_model, {0: torch.randn(16)}, strength=5.0):
        pass
    assert all(len(l._forward_hooks) == 0 for l in decoder_layers(tiny_model))
    assert torch.allclose(base, _logits(tiny_model, ids))


def test_hooks_removed_on_error(tiny_model):
    with pytest.raises(RuntimeError):
        with steer(tiny_model, {0: torch.randn(16)}):
            raise RuntimeError("boom")
    assert all(len(l._forward_hooks) == 0 for l in decoder_layers(tiny_model))
