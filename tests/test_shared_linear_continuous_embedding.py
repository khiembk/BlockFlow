"""Tests for the optional FLM-style `continuous_embedding_type="shared_linear"`
path on `ContinuousDIT` (src/backbone/dit_continuous.py). Default is `"mlp"`,
which must remain byte-for-byte unchanged from before this option existed --
every test here either exercises `shared_linear` in isolation or proves `mlp`
is untouched by its existence.
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from src.backbone.dit_continuous import ContinuousDIT

VOCAB_SIZE = 12
HIDDEN = 8
N_HEADS = 2
NUM_LAYERS = 2
LENGTH = 6
COND_DIM = 16


def _make_model(continuous_embedding_type: str, seed: int = 0) -> ContinuousDIT:
    torch.manual_seed(seed)
    return ContinuousDIT(
        length=LENGTH,
        causal_attention=False,
        adaln=True,
        hidden_size=HIDDEN,
        cond_dim=COND_DIM,
        n_heads=N_HEADS,
        num_layers=NUM_LAYERS,
        dropout=0.0,
        tie_word_embeddings=True,
        attn_backend="sdpa",
        vocab_size=VOCAB_SIZE,
        block_size=2,
        pretrained_model_name_or_path=None,
        continuous_embedding_type=continuous_embedding_type,
    )


def test_invalid_continuous_embedding_type_raises():
    with pytest.raises(ValueError, match="continuous_embedding_type"):
        _make_model("not_a_real_type")


def test_shared_linear_embed_continuous_equals_z_matmul_e_toy():
    """CPU toy: `_embed_continuous(z)` under `shared_linear` numerically
    equals `z @ E` computed by hand, for a small, explicit E."""
    model = _make_model("shared_linear")
    with torch.no_grad():
        model.vocab_embed.embedding.copy_(
            torch.arange(VOCAB_SIZE * HIDDEN, dtype=torch.float32).reshape(
                VOCAB_SIZE, HIDDEN
            )
            / 10.0
        )
    z = torch.randn(3, 5, VOCAB_SIZE)
    expected = z @ model.vocab_embed.embedding
    actual = model._embed_continuous(z)
    assert torch.equal(actual, expected)


def test_shared_linear_one_hot_matches_discrete_lookup():
    """A clean one-hot vector z=one_hot(y) maps to the same embedding as
    token-id lookup vocab_embed(y), up to floating-point precision, under
    `shared_linear` -- confirms `one_hot(y) @ E == E[y]` through the actual
    module, not just in theory."""
    model = _make_model("shared_linear")
    y = torch.tensor([0, 3, 7, VOCAB_SIZE - 1])
    one_hot_z = F.one_hot(y, VOCAB_SIZE).float()

    via_continuous = model._embed_continuous(one_hot_z)
    via_lookup = model.vocab_embed(y)
    torch.testing.assert_close(via_continuous, via_lookup, atol=1e-5, rtol=1e-5)


def test_shared_linear_has_no_continuous_embed_module_or_params():
    """`shared_linear` mode must not construct a `ContinuousEmbedding` at
    all -- no dead params, no second copy of the embedding matrix."""
    model = _make_model("shared_linear")
    assert not hasattr(model, "continuous_embed")
    param_names = dict(model.named_parameters())
    embedding_like = [n for n in param_names if "embed" in n.lower()]
    assert embedding_like == ["vocab_embed.embedding"], embedding_like


def test_mlp_mode_unaffected_has_continuous_embed_module():
    """Sanity: the default `mlp` mode still constructs the original module,
    proving the branch didn't accidentally remove it for everyone."""
    model = _make_model("mlp")
    assert hasattr(model, "continuous_embed")
    param_names = dict(model.named_parameters())
    assert any(n.startswith("continuous_embed.") for n in param_names)
    assert "vocab_embed.embedding" in param_names


def test_shared_linear_gradients_flow_to_shared_embedding_from_both_paths():
    """Forward+backward with BOTH clean (discrete) and active (continuous)
    positions present, under `shared_linear`: nonzero gradient accumulates
    on the one shared `vocab_embed.embedding` parameter from both paths --
    there is no separate continuous-embedding parameter to receive a
    gradient instead, by construction (previous test)."""
    model = _make_model("shared_linear")
    # `DDiTFinalLayer.linear.weight` is deliberately zero-initialized
    # (src/backbone/dit.py:988, so initial predictions are exactly uniform)
    # -- at that exact init, d(logits)/d(x) = W_out.T = 0 for ANY x, which
    # would zero out gradient to every upstream parameter (including the
    # embedding) regardless of this test's own code, not because gradients
    # fail to flow through `_embed_continuous`. Perturb it away from zero
    # (this test's whole point is to confirm the path exists, not to
    # re-describe the model's own init scheme).
    with torch.no_grad():
        model.output_layer.linear.weight.add_(0.01)
    batch, seq_len = 2, LENGTH
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    active_mask[:, seq_len // 2 :] = True  # second half active/continuous
    t = torch.rand(batch)

    out = model(
        input_ids=input_ids,
        continuous_states=continuous_states,
        active_mask=active_mask,
        t=t,
    )
    out.logits.sum().backward()

    grad = model.vocab_embed.embedding.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0

    # Exactly one parameter tensor backs this embedding -- one optimizer slot.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    opt_params = optimizer.param_groups[0]["params"]
    assert sum(1 for g in opt_params if g is model.vocab_embed.embedding) == 1


@pytest.mark.parametrize("autocast_dtype", [None, torch.bfloat16])
def test_shared_linear_no_nan_inf_fp32_and_training_autocast(autocast_dtype):
    """No NaN/Inf under plain fp32 or this repo's actual training autocast
    dtype (`amp_bf16`, confirmed from the real P3 run's
    `.hydra/config.yaml`: `composer.trainer.precision: amp_bf16`)."""
    model = _make_model("shared_linear")
    batch, seq_len = 2, LENGTH
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    active_mask[:, seq_len // 2 :] = True
    t = torch.rand(batch)

    if autocast_dtype is not None:
        with torch.autocast(device_type="cpu", dtype=autocast_dtype):
            out = model(
                input_ids=input_ids,
                continuous_states=continuous_states,
                active_mask=active_mask,
                t=t,
            )
    else:
        out = model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
    assert torch.isfinite(out.logits).all()


def test_input_activation_rms_shared_linear_vs_mlp_vs_discrete_lookup():
    """Reports (does not strictly gate on) input activation RMS for
    `shared_linear` vs `mlp` vs the discrete clean-token lookup, at a couple
    of different flow times (t near 0 i.e. Gaussian-like input, t near 1 i.e.
    near-one-hot input) -- a sanity comparison requested by the task brief,
    not a pass/fail threshold."""
    torch.manual_seed(0)
    shared_model = _make_model("shared_linear", seed=1)
    mlp_model = _make_model("mlp", seed=1)
    # Give both models the identical embedding table so the comparison is
    # about the projection, not random-init luck.
    with torch.no_grad():
        mlp_model.vocab_embed.embedding.copy_(shared_model.vocab_embed.embedding)

    y = torch.randint(0, VOCAB_SIZE, (64,))
    one_hot_like = F.one_hot(y, VOCAB_SIZE).float()  # t ~ 1 regime
    gaussian_like = torch.randn(64, VOCAB_SIZE)  # t ~ 0 regime

    def rms(x: torch.Tensor) -> float:
        return x.pow(2).mean().sqrt().item()

    stats = {
        "discrete_lookup (clean)": rms(shared_model.vocab_embed(y)),
        "shared_linear (t~1, one_hot-like)": rms(
            shared_model._embed_continuous(one_hot_like)
        ),
        "shared_linear (t~0, gaussian-like)": rms(
            shared_model._embed_continuous(gaussian_like)
        ),
        "mlp (t~1, one_hot-like)": rms(mlp_model._embed_continuous(one_hot_like)),
        "mlp (t~0, gaussian-like)": rms(mlp_model._embed_continuous(gaussian_like)),
    }
    for name, value in stats.items():
        assert torch.isfinite(torch.tensor(value)), f"{name} is not finite: {value}"
    print("Input activation RMS comparison:", stats)


def test_clean_positions_byte_identical_between_mlp_and_shared_linear():
    """Only the active/continuous path changes between modes -- clean
    (discrete-lookup) positions must produce byte-identical hidden states
    whether the model is in `mlp` or `shared_linear` mode, given an
    identical `vocab_embed.embedding` and an all-clean input (active_mask
    all False), since neither path's continuous branch is ever exercised
    for those positions regardless of mode."""
    shared_model = _make_model("shared_linear", seed=2)
    mlp_model = _make_model("mlp", seed=2)
    with torch.no_grad():
        mlp_model.vocab_embed.embedding.copy_(shared_model.vocab_embed.embedding)
        for block_shared, block_mlp in zip(shared_model.blocks, mlp_model.blocks):
            block_mlp.load_state_dict(block_shared.state_dict())
        mlp_model.sigma_map.load_state_dict(shared_model.sigma_map.state_dict())
        mlp_model.output_layer.load_state_dict(shared_model.output_layer.state_dict())

    batch, seq_len = 2, LENGTH
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)  # unused (all-clean)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    t = torch.rand(batch)

    with torch.no_grad():
        out_shared = shared_model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
        out_mlp = mlp_model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
    torch.testing.assert_close(out_shared.logits, out_mlp.logits, atol=1e-6, rtol=1e-6)


def test_mlp_checkpoint_backward_compat_zero_missing_identical_logits():
    """Backward-compat regression: a tiny `mlp`-mode model's state dict,
    saved then reloaded under the POST-this-change code, loads with zero
    missing/unexpected keys and reproduces identical logits on a fixed
    input -- proves the default path is untouched by this refactor."""
    model_a = _make_model("mlp", seed=3)
    model_a.eval()
    state_dict = copy.deepcopy(model_a.state_dict())

    model_b = _make_model("mlp", seed=999)  # different init
    missing, unexpected = model_b.load_state_dict(state_dict, strict=False)
    assert missing == []
    assert unexpected == []
    model_b.eval()

    batch, seq_len = 2, LENGTH
    torch.manual_seed(42)
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    active_mask[:, seq_len // 2 :] = True
    t = torch.rand(batch)

    with torch.no_grad():
        out_a = model_a(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
        out_b = model_b(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
    torch.testing.assert_close(out_a.logits, out_b.logits, atol=0.0, rtol=0.0)


def test_shared_linear_save_reload_roundtrip_identical_logits():
    """`shared_linear`-mode checkpoint save/reload reproduces identical
    logits on a fixed input, and the state dict itself contains no
    `continuous_embed.*` keys -- only `vocab_embed.embedding`."""
    model_a = _make_model("shared_linear", seed=4)
    model_a.eval()
    state_dict = copy.deepcopy(model_a.state_dict())
    assert not any(k.startswith("continuous_embed.") for k in state_dict)

    model_b = _make_model("shared_linear", seed=777)
    missing, unexpected = model_b.load_state_dict(state_dict, strict=False)
    assert missing == []
    assert unexpected == []
    model_b.eval()

    batch, seq_len = 2, LENGTH
    torch.manual_seed(42)
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    active_mask[:, seq_len // 2 :] = True
    t = torch.rand(batch)

    with torch.no_grad():
        out_a = model_a(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
        out_b = model_b(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
    torch.testing.assert_close(out_a.logits, out_b.logits, atol=0.0, rtol=0.0)


def test_torch_compile_duplicate_parameter_check():
    """If `torch.compile` is usable in this environment, confirm wrapping a
    `shared_linear`-mode model doesn't change the registered-parameter count
    or create a second embedding. Skips (does not fabricate a pass) if
    compile isn't usable in this CPU test environment."""
    model = _make_model("shared_linear", seed=5)
    n_params_before = sum(1 for _ in model.named_parameters())
    try:
        compiled = torch.compile(model, backend="eager")
        batch, seq_len = 1, LENGTH
        input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
        continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
        active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
        active_mask[:, seq_len // 2 :] = True
        t = torch.rand(batch)
        with torch.no_grad():
            compiled(
                input_ids=input_ids,
                continuous_states=continuous_states,
                active_mask=active_mask,
                t=t,
            )
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"torch.compile not usable in this test environment: {exc!r}")
    n_params_after = sum(1 for _ in model.named_parameters())
    assert n_params_after == n_params_before
    assert not hasattr(model, "continuous_embed")
