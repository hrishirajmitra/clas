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


def test_clamp_sets_subspace_coordinates_and_keeps_the_rest():
    from steer.hooks import Clamp

    torch.manual_seed(0)
    basis = torch.linalg.qr(torch.randn(16, 3)).Q.T  # (3, 16), orthonormal rows
    centre, target = torch.randn(16), torch.randn(3)
    hidden = torch.randn(2, 5, 16)
    out = Clamp(basis, centre, target)(hidden)
    assert torch.allclose((out - centre) @ basis.T, target.expand(2, 5, 3), atol=1e-5)
    off = torch.eye(16) - basis.T @ basis  # projector onto the orthogonal complement
    assert torch.allclose(out @ off, hidden @ off, atol=1e-5)
    assert torch.allclose(Clamp(basis, centre, target)(out), out, atol=1e-5)  # idempotent


def test_sparse_moves_only_the_coordinates_where_the_means_differ_most():
    from steer.hooks import sparse

    src, tgt = torch.zeros(16), torch.zeros(16)
    tgt[[3, 7, 11]] = torch.tensor([5.0, -4.0, 0.5])  # coordinate 11 differs least
    hidden = torch.randn(2, 5, 16)
    out = sparse(src, tgt, k=2)(hidden)
    assert torch.equal(out[..., 3], torch.full((2, 5), 5.0))
    assert torch.equal(out[..., 7], torch.full((2, 5), -4.0))
    keep = [d for d in range(16) if d not in (3, 7)]
    assert torch.equal(out[..., keep], hidden[..., keep])
    half = sparse(src, tgt, k=2, strength=0.5)(hidden)
    assert torch.allclose(half[..., 3], (hidden[..., 3] + 5.0) / 2)


def test_schedule_limits_which_passes_are_edited(tiny_model):
    from steer.hooks import Add, intervene

    ids = torch.randint(0, 64, (1, 5))

    def run(**kw):
        with torch.no_grad(), intervene(tiny_model, {1: Add(torch.ones(16), 5.0)}, **kw):
            return tiny_model.generate(ids, do_sample=False, max_new_tokens=4, pad_token_id=0)

    with torch.no_grad():
        base = tiny_model.generate(ids, do_sample=False, max_new_tokens=4, pad_token_id=0)
    assert torch.equal(run(prompt="none", steps=1), base)  # only the prompt pass, and it is skipped
    assert torch.equal(run(steps=0), base)
    assert torch.equal(run(prompt="all"), run(prompt="all", steps=10))  # more steps than passes


def test_last_prompt_mode_only_touches_final_position(tiny_model):
    from steer.hooks import Add, intervene

    # Compare logits rather than recorded hidden states: the model records those with its
    # own hooks, which may run before ours. Causal attention means an edit at the last
    # position cannot reach the logits of earlier positions.
    ids = torch.randint(0, 64, (1, 5))
    base = _logits(tiny_model, ids)
    with intervene(tiny_model, {1: Add(torch.ones(16), 5.0)}, prompt="last"):
        edited = _logits(tiny_model, ids)
    assert torch.allclose(base[:, :-1], edited[:, :-1], atol=1e-6)
    assert not torch.allclose(base[:, -1], edited[:, -1])


def test_schedule_weight_fades_to_the_floor():
    from steer.hooks import schedule_weight

    assert schedule_weight(100) == 1.0  # no step limit
    assert [schedule_weight(s, steps=2) for s in range(4)] == [1.0, 1.0, 0.0, 0.0]
    fading = [schedule_weight(s, steps=2, fade=3, floor=0.2) for s in range(7)]
    assert fading[:2] == [1.0, 1.0] and fading[5:] == [0.2, 0.2]
    assert all(a > b for a, b in zip(fading[1:5], fading[2:6]))  # strictly falling in between


def test_floor_keeps_a_fraction_of_the_edit(tiny_model):
    from steer.hooks import Add, intervene

    ids = torch.randint(0, 64, (1, 5))
    vec = torch.ones(16)
    with intervene(tiny_model, {1: Add(vec, 5.0)}, steps=0, floor=0.4):
        faded = _logits(tiny_model, ids)
    with intervene(tiny_model, {1: Add(vec, 2.0)}):
        direct = _logits(tiny_model, ids)
    assert torch.allclose(faded, direct, atol=1e-5)


def test_gate_moves_states_up_to_the_target_and_no_further():
    from steer.hooks import gate

    torch.manual_seed(0)
    src, tgt = torch.randn(16), torch.randn(16)
    unit = (tgt - src) / (tgt - src).norm()
    edit = gate(src, tgt)
    coord = lambda h: (h - src) @ unit
    full = (tgt - src).norm()
    below = src + torch.randn(4, 16) * 0.1
    assert torch.allclose(coord(edit(below)), full.expand(4), atol=1e-5)
    beyond = tgt + 2.0 * unit
    assert torch.allclose(edit(beyond), beyond)  # already past the target: untouched
    off = torch.eye(16) - torch.outer(unit, unit)
    assert torch.allclose(edit(below) @ off, below @ off, atol=1e-5)
    half = gate(src, tgt, strength=0.5)(src)
    assert torch.allclose(coord(half), full / 2, atol=1e-5)


def test_loop_release_fires_on_a_repeating_tail_only():
    from steer.hooks import LoopRelease

    rel = LoopRelease(scale=0.0, hold=3, window=4, max_period=6, pad_token_id=0)
    prompt = torch.tensor([[9, 9, 9, 9, 9, 9, 9, 9], [9, 9, 9, 9, 9, 9, 9, 9]])
    rel(prompt, None)  # a repetitive prompt must not count
    assert rel.row_weights() is None
    loop = torch.tensor([1, 2, 3, 1, 2, 3, 1, 2])      # period 3
    plain = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])
    rel(torch.cat([prompt, torch.stack([loop, plain])], dim=1), None)
    assert rel.row_weights().tolist() == [0.0, 1.0]
    assert rel.fired.tolist() == [True, False]
    # Once both rows stop repeating, the hold runs out after three more passes.
    ids = torch.cat([prompt, torch.stack([plain, plain])], dim=1)
    for expected in ([0.0, 1.0], [0.0, 1.0], None):
        rel(ids, None)
        got = rel.row_weights()
        assert (got.tolist() if got is not None else None) == expected


def test_loop_release_ignores_padding_after_the_end():
    from steer.hooks import LoopRelease

    rel = LoopRelease(window=4, max_period=6, pad_token_id=0)
    rel(torch.tensor([[5, 6]]), None)
    rel(torch.tensor([[5, 6, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0]]), None)
    assert rel.row_weights() is None and not rel.fired.any()


def test_row_weights_scale_the_edit_per_sequence(tiny_model):
    from steer.hooks import Add, intervene

    ids = torch.randint(0, 64, (2, 5))
    base = _logits(tiny_model, ids)
    weights = lambda: torch.tensor([0.0, 1.0])
    with intervene(tiny_model, {1: Add(torch.randn(16), 5.0)}, row_weights=weights):
        _logits(tiny_model, ids)            # the prompt pass is never scaled per sequence
        second = _logits(tiny_model, ids)
    assert torch.allclose(base[0], second[0], atol=1e-6)
    assert not torch.allclose(base[1], second[1])


def test_chain_applies_edits_in_order_and_away_gate_spares_target_like_states():
    from steer.hooks import Add, Chain, gate

    torch.manual_seed(1)
    src, tgt, other = torch.randn(16), torch.randn(16), torch.randn(16)
    h = torch.randn(3, 16)
    a, b = Add(torch.ones(16)), Add(2 * torch.ones(16))
    assert torch.allclose(Chain(a, b)(h), h + 3)
    away = gate(other, tgt)
    assert torch.allclose(away(tgt + 0.0), tgt, atol=1e-5)  # the target mean is left alone
    unit = (tgt - other) / (tgt - other).norm()
    near = other + 0.1 * torch.randn(16)
    assert ((away(near) - other) @ unit - (tgt - other).norm()).abs() < 1e-4


def test_early_edit_acts_on_the_prompt_and_first_tokens_then_stops():
    from steer.hooks import Add, Early

    edit = Early(Add(torch.ones(4)), steps=2)
    prompt, token = torch.zeros(1, 3, 4), torch.zeros(1, 1, 4)
    assert torch.equal(edit(prompt), prompt + 1)   # pass 1: the prompt
    assert torch.equal(edit(token), token + 1)     # pass 2: first new token
    assert torch.equal(edit(token), token)         # pass 3 onwards: untouched
    assert torch.equal(edit(prompt), prompt + 1)   # a new prompt restarts the count


def test_from_last_spares_the_question_positions_but_not_new_tokens():
    from steer.hooks import Add, Early, FromLast

    prompt, token = torch.zeros(2, 3, 4), torch.zeros(2, 1, 4)
    out = FromLast(Add(torch.ones(4)))(prompt)
    assert torch.equal(out[:, :-1], prompt[:, :-1])
    assert torch.equal(out[:, -1], prompt[:, -1] + 1)
    assert torch.equal(prompt, torch.zeros(2, 3, 4))  # the input is not edited in place
    assert torch.equal(FromLast(Add(torch.ones(4)))(token), token + 1)
    timed = Early(FromLast(Add(torch.ones(4))), steps=2)
    assert torch.equal(timed(prompt)[:, -1], prompt[:, -1] + 1)
    assert torch.equal(timed(token), token + 1)
    assert torch.equal(timed(token), token)


def test_keep_norm_turns_the_state_without_lengthening_it():
    from steer.hooks import Add, KeepNorm

    torch.manual_seed(0)
    hidden, push = torch.randn(2, 3, 8), 5 * torch.randn(8)
    out = KeepNorm(Add(push))(hidden)
    assert torch.allclose(out.norm(dim=-1), hidden.norm(dim=-1), atol=1e-5)
    plain = Add(push)(hidden)
    cos = torch.nn.functional.cosine_similarity(out, plain, dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5)  # same direction as the push
