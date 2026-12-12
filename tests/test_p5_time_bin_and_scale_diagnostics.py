"""P5 Part A/B correctness tests: analytical-posterior physical-time
behavior, evaluation determinism, and a regression guard confirming the new
P5 diagnostic scripts never call `_prepare_inputs()` twice for the same
model/tau pair (which would risk comparing predictions against a mask or
`z_tau` built from a different random draw)."""
from __future__ import annotations

import torch

from scripts.eval.gaussian_evidence_channel import (
    channel_posterior,
    run_channel_vs_model_at_tau,
)
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB = 12
HIDDEN = 8


def _tiny_model():
    config = AdaptiveBlockFlowConfig(
        commit_size=2,
        sampling_eps=1e-3,
        length=6,
        backbone_config={
            "_target_": "src.backbone.dit_continuous.ContinuousDIT",
            "length": 6,
            "causal_attention": False,
            "adaln": True,
            "hidden_size": HIDDEN,
            "cond_dim": 8,
            "n_heads": 2,
            "num_layers": 1,
            "dropout": 0.0,
            "tie_word_embeddings": True,
            "attn_backend": "sdpa",
            "vocab_size": VOCAB,
            "block_size": 2,
            "pretrained_model_name_or_path": None,
            "pretrained_embedding_model": None,
            "freeze_pretrained_embeddings": True,
        },
        noise_config=None,
        tokenization_config={
            "vocab_size": VOCAB, "mask_token_id": 1, "pad_token_id": 0,
            "bos_token_id": 2, "eos_token_id": 2, "pad_vocab_size_multiple": 1,
        },
        attn_backend="sdpa",
        flow_scope="next_block_only",
        active_attention="isolated_blocks",
    )

    class _Tok:
        pad_token_id = 0

    model = AdaptiveBlockFlow(config, tokenizer=_Tok())
    model.eval()
    return model


def test_channel_posterior_physical_time_behavior_known_values():
    """At tau->0 (beta->0), the posterior should be uniform regardless of
    z_tau. At tau close to 1 (beta large), the posterior should concentrate
    on the coordinate with the largest z_tau value."""
    z = torch.tensor([[[5.0, -5.0, 0.0, 0.0]]])
    p_low = channel_posterior(z, torch.tensor([[1e-6]]))
    assert torch.allclose(p_low, torch.full_like(p_low, 0.25), atol=1e-3)

    p_high = channel_posterior(z, torch.tensor([[0.999]]))
    assert p_high.argmax(dim=-1).item() == 0
    assert p_high[0, 0, 0].item() > 0.9


def test_channel_posterior_finite_near_tau_equals_one():
    z = torch.randn(2, 3, 16)
    p = channel_posterior(z, torch.tensor([[0.999999]]))
    assert torch.isfinite(p).all()
    assert torch.allclose(p.sum(dim=-1), torch.ones(2, 3), atol=1e-4)


def test_determinism_same_seed_identical_posterior_and_mask():
    model = _tiny_model()
    input_ids = torch.randint(3, VOCAB, (2, 6))
    attention_mask = torch.ones(2, 6, dtype=torch.bool)

    r1 = run_channel_vs_model_at_tau(
        model, input_ids, attention_mask, tau=0.5, base_seed=777,
        device=torch.device("cpu"), skip_model_posterior=True,
    )
    r2 = run_channel_vs_model_at_tau(
        model, input_ids, attention_mask, tau=0.5, base_seed=777,
        device=torch.device("cpu"), skip_model_posterior=True,
    )
    assert r1.channel.as_dict() == r2.channel.as_dict()


def test_prepare_inputs_called_exactly_once_per_tau_call(monkeypatch):
    """Regression guard: `run_channel_vs_model_at_tau` -- the helper both new
    P5 scripts build on -- must call `_prepare_inputs` exactly once per
    invocation, never twice with different random draws."""
    model = _tiny_model()
    input_ids = torch.randint(3, VOCAB, (2, 6))
    attention_mask = torch.ones(2, 6, dtype=torch.bool)

    call_count = {"n": 0}
    original = model._prepare_inputs

    def _counting_wrapper(*args, **kwargs):
        call_count["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "_prepare_inputs", _counting_wrapper)

    run_channel_vs_model_at_tau(
        model, input_ids, attention_mask, tau=0.5, base_seed=123,
        device=torch.device("cpu"), skip_model_posterior=False,
        force_full_active=True,
    )
    assert call_count["n"] == 1, (
        f"_prepare_inputs called {call_count['n']} times, expected exactly 1"
    )


def test_prepare_inputs_called_exactly_once_realistic_block_variant(monkeypatch):
    model = _tiny_model()
    input_ids = torch.randint(3, VOCAB, (2, 6))
    attention_mask = torch.ones(2, 6, dtype=torch.bool)

    call_count = {"n": 0}
    original = model._prepare_inputs

    def _counting_wrapper(*args, **kwargs):
        call_count["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "_prepare_inputs", _counting_wrapper)

    run_channel_vs_model_at_tau(
        model, input_ids, attention_mask, tau=0.5, base_seed=123,
        device=torch.device("cpu"), skip_model_posterior=False,
        force_full_active=False,
    )
    assert call_count["n"] == 1
