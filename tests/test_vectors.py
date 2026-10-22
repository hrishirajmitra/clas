import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from steer.vectors import diffmean, layer_sums


@pytest.fixture(scope="module")
def tiny_model():
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).eval()


def test_layer_sums_match_hidden_states_and_ignore_padding(tiny_model):
    ids = torch.randint(0, 64, (2, 6))
    mask = torch.ones_like(ids)
    mask[1, 4:] = 0  # second sequence has two pad positions
    sums, count = layer_sums(tiny_model, ids, mask)
    assert count == 10 and sums.shape == (3, 16)

    with torch.no_grad():
        hs = tiny_model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    keep = mask.bool()
    # hidden_states[i + 1] is layer i's output; the last one has the final norm applied, so skip it
    for layer in range(2):
        expected = hs[layer + 1][keep].float().sum(dim=0)
        assert torch.allclose(sums[layer], expected, atol=1e-4)


def test_diffmean_points_from_source_to_target():
    means = {"a": torch.zeros(2, 4), "b": torch.ones(2, 4)}
    vec = diffmean(means, "a", "b")
    assert set(vec) == {0, 1}
    assert torch.equal(vec[0], torch.ones(4))
    assert torch.equal(diffmean(means, "b", "a")[1], -torch.ones(4))


def test_skip_first_drops_one_token_per_sequence_for_either_padding_side(tiny_model):
    ids = torch.randint(0, 64, (2, 6))
    right = torch.ones_like(ids)
    right[1, 4:] = 0
    left = torch.ones_like(ids)
    left[1, :2] = 0
    for mask in (right, left):
        full, n_full = layer_sums(tiny_model, ids, mask)
        part, n_part = layer_sums(tiny_model, ids, mask, skip_first=True)
        assert n_full == 10 and n_part == 8
        assert not torch.allclose(full, part)
