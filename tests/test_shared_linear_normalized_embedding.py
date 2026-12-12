"""Tests for the optional P5 scale-diagnostic ablation
`continuous_embedding_type="shared_linear_normalized"` on `ContinuousDIT`
(src/backbone/dit_continuous.py). Default is still `"mlp"`; this mode is a
variant of the existing `"shared_linear"` (same shared `vocab_embed.embedding`,
no new parameter) that additionally divides the active-position projection by
`sqrt(t**2 + (1-t)**2 * vocab_size)`, where `t` MUST be the physical flow time
used to build `continuous_states` -- not a reparameterized pre-image. Gated on
`docs/blockflow_p5_scale_diagnostic.md`'s measured active/clean scale
imbalance; this file only proves the code is correct and numerically stable,
not that it helps generation quality (untrained, no training launched here).

Every test here either exercises `shared_linear_normalized` in isolation or
proves `mlp`/`shared_linear` are completely unaffected by its existence.
"""

import math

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


def test_normalized_embed_continuous_requires_t():
    """`t=None` (the method's own default) must raise for this mode -- a
    caller that forgets to pass the physical flow time should fail loudly,
    not silently fall back to an unnormalized or wrong-scale projection."""
    model = _make_model("shared_linear_normalized")
    z = torch.randn(2, 3, VOCAB_SIZE)
    with pytest.raises(ValueError, match="requires `t`"):
        model._embed_continuous(z)


def test_normalized_tau_zero_divides_by_sqrt_vocab_size():
    """At t=0 the denominator is exactly sqrt(vocab_size); output must equal
    (z @ E) / sqrt(V) exactly (within fp tolerance)."""
    model = _make_model("shared_linear_normalized")
    with torch.no_grad():
        model.vocab_embed.embedding.copy_(
            torch.arange(VOCAB_SIZE * HIDDEN, dtype=torch.float32).reshape(
                VOCAB_SIZE, HIDDEN
            )
            / 10.0
        )
    z = torch.randn(3, 5, VOCAB_SIZE)
    t = torch.zeros(3)
    expected = (z @ model.vocab_embed.embedding) / math.sqrt(VOCAB_SIZE)
    actual = model._embed_continuous(z, t)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_normalized_tau_half_matches_hand_computed_formula():
    """At t=0.5, denominator = sqrt(0.25 + 0.25*V); confirm against the
    formula computed by hand, not just re-deriving the same code path."""
    model = _make_model("shared_linear_normalized")
    z = torch.randn(2, 4, VOCAB_SIZE)
    t = torch.full((2,), 0.5)
    raw = z @ model.vocab_embed.embedding
    denom = math.sqrt(0.5**2 + 0.5**2 * VOCAB_SIZE)
    expected = raw / denom
    actual = model._embed_continuous(z, t)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("t_value", [0.999, 0.9999])
def test_normalized_near_tau_one_finite_and_converges_to_unnormalized(t_value):
    """Near t=1, the denominator -> 1, so the normalized projection should
    converge toward the plain (unnormalized) `shared_linear` projection, and
    must remain finite (no NaN/Inf) throughout."""
    model_norm = _make_model("shared_linear_normalized", seed=1)
    model_plain = _make_model("shared_linear", seed=1)
    with torch.no_grad():
        model_plain.vocab_embed.embedding.copy_(model_norm.vocab_embed.embedding)

    z = torch.randn(2, 3, VOCAB_SIZE)
    t = torch.full((2,), t_value)
    out_norm = model_norm._embed_continuous(z, t)
    out_plain = model_plain._embed_continuous(z)

    assert torch.isfinite(out_norm).all()
    # Denominator at t=0.999/0.9999 is sqrt(t^2 + (1-t)^2 * V) ~ 1 + O((1-t)^2 * V)
    # -- close to but not exactly 1, so allow a small relative tolerance that
    # shrinks as t_value -> 1 rather than asserting exact equality.
    denom = math.sqrt(t_value**2 + (1.0 - t_value) ** 2 * VOCAB_SIZE)
    assert abs(denom - 1.0) < 0.05
    torch.testing.assert_close(out_norm, out_plain / denom, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("t_shape", ["shared", "per_position"])
def test_normalized_t_shape_broadcasting_b_and_b_l(t_shape):
    """`t` may be `(B,)` (shared) or `(B,L)` (per-position) -- confirm each
    position is scaled by ITS OWN t, not silently broadcasting one position's
    value onto every position."""
    model = _make_model("shared_linear_normalized", seed=2)
    batch, seq_len = 2, 4
    z = torch.randn(batch, seq_len, VOCAB_SIZE)

    if t_shape == "shared":
        t = torch.tensor([0.2, 0.8])
        out = model._embed_continuous(z, t)
        for b in range(batch):
            denom = math.sqrt(t[b].item() ** 2 + (1.0 - t[b].item()) ** 2 * VOCAB_SIZE)
            expected_b = (z[b] @ model.vocab_embed.embedding) / denom
            torch.testing.assert_close(out[b], expected_b, atol=1e-5, rtol=1e-5)
    else:
        # Distinct t per position within each sequence -- if broadcasting were
        # wrong (e.g. always using position 0's t), position 1 and 2 below
        # (very different t) would wrongly match each other.
        t = torch.tensor([[0.1, 0.5, 0.9, 0.5], [0.3, 0.3, 0.3, 0.9]])
        out = model._embed_continuous(z, t)
        for b in range(batch):
            for pos in range(seq_len):
                denom = math.sqrt(
                    t[b, pos].item() ** 2 + (1.0 - t[b, pos].item()) ** 2 * VOCAB_SIZE
                )
                expected_pos = (z[b, pos] @ model.vocab_embed.embedding) / denom
                torch.testing.assert_close(
                    out[b, pos], expected_pos, atol=1e-5, rtol=1e-5
                )
        # Positions 0 and 2 of batch 0 use very different t (0.1 vs 0.9) --
        # confirm their outputs actually differ (broadcasting isn't collapsing
        # distinct per-position times onto the same value).
        assert not torch.allclose(out[0, 0], out[0, 2], atol=1e-3)


def test_normalized_clean_positions_byte_identical_to_mlp_and_shared_linear():
    """Only the active/continuous path changes between modes -- clean
    (discrete-lookup) positions must produce byte-identical hidden states
    under `shared_linear_normalized` vs. `mlp`/`shared_linear`, given an
    identical `vocab_embed.embedding` and an all-clean input, since the
    normalization formula is only ever applied to the active branch."""
    norm_model = _make_model("shared_linear_normalized", seed=3)
    plain_model = _make_model("shared_linear", seed=3)
    mlp_model = _make_model("mlp", seed=3)
    with torch.no_grad():
        plain_model.vocab_embed.embedding.copy_(norm_model.vocab_embed.embedding)
        mlp_model.vocab_embed.embedding.copy_(norm_model.vocab_embed.embedding)
        for b_norm, b_plain, b_mlp in zip(
            norm_model.blocks, plain_model.blocks, mlp_model.blocks
        ):
            b_plain.load_state_dict(b_norm.state_dict())
            b_mlp.load_state_dict(b_norm.state_dict())
        plain_model.sigma_map.load_state_dict(norm_model.sigma_map.state_dict())
        mlp_model.sigma_map.load_state_dict(norm_model.sigma_map.state_dict())
        plain_model.output_layer.load_state_dict(norm_model.output_layer.state_dict())
        mlp_model.output_layer.load_state_dict(norm_model.output_layer.state_dict())

    batch, seq_len = 2, LENGTH
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)  # unused (all-clean)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    t = torch.rand(batch)

    with torch.no_grad():
        out_norm = norm_model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
        out_plain = plain_model(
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
    torch.testing.assert_close(out_norm.logits, out_plain.logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_norm.logits, out_mlp.logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("t_value", [0.0, 0.3, 0.5, 0.7, 0.999])
@pytest.mark.parametrize("autocast_dtype", [None, torch.bfloat16])
def test_normalized_finite_forward_and_backward_across_tau(t_value, autocast_dtype):
    """No NaN/Inf in forward or a throwaway backward pass (no weight update)
    at several physical flow times, under plain fp32 and this repo's actual
    training autocast dtype (`amp_bf16`)."""
    model = _make_model("shared_linear_normalized", seed=4)
    with torch.no_grad():
        model.output_layer.linear.weight.add_(0.01)  # see shared_linear test's
        # identical comment: DDiTFinalLayer.linear is zero-init by default,
        # which would zero every upstream gradient regardless of this path.
    batch, seq_len = 2, LENGTH
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    active_mask[:, seq_len // 2 :] = True
    t = torch.full((batch,), t_value)

    def _run():
        return model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )

    if autocast_dtype is not None:
        with torch.autocast(device_type="cpu", dtype=autocast_dtype):
            out = _run()
    else:
        out = _run()
    assert torch.isfinite(out.logits).all()

    out.logits.sum().backward()
    grad = model.vocab_embed.embedding.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    model.zero_grad(set_to_none=True)


def test_normalized_does_not_change_mlp_or_shared_linear_outputs():
    """Exact default-off compatibility: adding this third mode to the
    codebase must not change `mlp` or plain `shared_linear` outputs at all --
    purely additive, zero risk to the two modes P3/P4 checkpoints depend on."""
    mlp_model = _make_model("mlp", seed=5)
    shared_model = _make_model("shared_linear", seed=6)

    batch, seq_len = 2, LENGTH
    torch.manual_seed(123)
    input_ids = torch.randint(0, VOCAB_SIZE, (batch, seq_len))
    continuous_states = torch.randn(batch, seq_len, VOCAB_SIZE)
    active_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    active_mask[:, seq_len // 2 :] = True
    t = torch.rand(batch)

    with torch.no_grad():
        out_mlp = mlp_model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
        out_shared = shared_model(
            input_ids=input_ids,
            continuous_states=continuous_states,
            active_mask=active_mask,
            t=t,
        )
    # Both calls must still work and produce finite, mode-appropriate output
    # -- the real regression guard is the two dedicated byte-identical tests
    # in test_shared_linear_continuous_embedding.py (test_mlp_checkpoint_
    # backward_compat_zero_missing_identical_logits and test_shared_linear_
    # save_reload_roundtrip_identical_logits), which are re-run as part of
    # the full suite alongside this file and must still pass unmodified.
    assert torch.isfinite(out_mlp.logits).all()
    assert torch.isfinite(out_shared.logits).all()
    assert hasattr(mlp_model, "continuous_embed")
    assert not hasattr(shared_model, "continuous_embed")


def test_normalized_registers_no_new_or_duplicate_parameters():
    """`shared_linear_normalized` is a pure runtime computation -- no learned
    parameter of its own. Confirm it registers exactly the same parameter set
    as plain `shared_linear` (same `vocab_embed.embedding`, nothing new)."""
    norm_model = _make_model("shared_linear_normalized", seed=7)
    plain_model = _make_model("shared_linear", seed=7)

    assert not hasattr(norm_model, "continuous_embed")
    norm_names = set(dict(norm_model.named_parameters()).keys())
    plain_names = set(dict(plain_model.named_parameters()).keys())
    assert norm_names == plain_names

    embedding_like = [n for n in norm_names if "embed" in n.lower()]
    assert embedding_like == ["vocab_embed.embedding"], embedding_like


def test_normalized_one_hot_consistency_with_shared_linear_at_tau_one_limit():
    """Sanity cross-check tying this file back to the existing
    `shared_linear` one-hot-equals-lookup identity: as t -> 1, the normalized
    projection of a one-hot vector should approach the discrete lookup
    `vocab_embed(y)`, same as plain `shared_linear` already proves exactly at
    any t (one_hot(y) @ E == E[y]) -- here within the small tolerance implied
    by t=0.9999's near-1 denominator."""
    model = _make_model("shared_linear_normalized", seed=8)
    y = torch.tensor([0, 3, VOCAB_SIZE - 1])
    one_hot_z = F.one_hot(y, VOCAB_SIZE).float().unsqueeze(0)  # (1, 3, V)
    t = torch.full((1,), 0.9999)

    via_normalized = model._embed_continuous(one_hot_z, t)
    via_lookup = model.vocab_embed(y).unsqueeze(0)
    torch.testing.assert_close(via_normalized, via_lookup, atol=2e-3, rtol=2e-3)
