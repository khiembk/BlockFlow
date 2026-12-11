"""CPU-only, no-checkpoint correctness checks for
`scripts/eval/gaussian_evidence_channel.py`'s plumbing: builds a tiny
`AdaptiveBlockFlow` (same structural conventions as
`tests/test_generate_samples_blockflow.py::_make_tiny_model`) and verifies the
forced-full-active override + channel/model posterior comparison runs and
produces internally-consistent diagnostics, without depending on the real
132M LM1B checkpoint (slow, environment-specific; see
`docs/blockflow_gaussian_evidence_results.md` for the real-checkpoint run).
"""

import torch

from scripts.eval.gaussian_evidence_channel import (
    beta_of_t,
    channel_posterior,
    force_full_active_revelation,
    run_channel_vs_model_at_tau,
)
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB_SIZE = 24
LENGTH = 16
COMMIT_SIZE = 4


def _make_tiny_model(seed: int = 0) -> AdaptiveBlockFlow:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": LENGTH,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": 16,
        "cond_dim": 16,
        "n_heads": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": VOCAB_SIZE,
        "block_size": COMMIT_SIZE,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
    }
    tokenization_config = {
        "vocab_size": VOCAB_SIZE,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=LENGTH,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    model.eval()
    return model


def test_beta_of_t_matches_closed_form():
    t = torch.tensor([0.2, 0.5, 0.8])
    expected = t / (1 - t) ** 2
    assert torch.allclose(beta_of_t(t), expected)


def test_channel_posterior_is_a_valid_distribution():
    torch.manual_seed(0)
    z = torch.randn(2, 5, VOCAB_SIZE)
    t = torch.full((2, 5), 0.5)
    p = channel_posterior(z, t)
    assert p.shape == z.shape
    assert torch.allclose(p.sum(dim=-1), torch.ones(2, 5), atol=1e-6)
    assert (p >= 0).all()


def test_channel_posterior_sharpens_as_t_increases():
    """Higher t -> larger beta(t) -> lower-entropy (sharper) posterior, for
    the SAME underlying z_t direction -- the channel becoming more confident
    as the interpolant approaches the clean one-hot target is the whole
    premise of the Gaussian-evidence task."""
    torch.manual_seed(1)
    z = torch.randn(1, 1, VOCAB_SIZE)
    entropies = []
    for t_val in (0.1, 0.5, 0.9):
        t = torch.full((1, 1), t_val)
        p = channel_posterior(z, t)
        entropy = -(p * torch.log(p.clamp_min(1e-12))).sum(-1).item()
        entropies.append(entropy)
    assert entropies[0] > entropies[1] > entropies[2]


def test_force_full_active_revelation_makes_every_valid_position_active():
    model = _make_tiny_model()
    input_ids = torch.randint(3, VOCAB_SIZE, (2, LENGTH))
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    context_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    with force_full_active_revelation(model):
        committed_mask, active_mask, clean_mask, _ = model._sample_revelation_masks(
            input_ids, attention_mask, context_mask
        )
    assert not committed_mask.any()
    assert active_mask.all()
    assert not clean_mask.any()
    # Override must not leak past the context manager -- the bound method
    # must be the model's real class method again, not the forced closure.
    assert (
        model._sample_revelation_masks.__func__
        is AdaptiveBlockFlow._sample_revelation_masks
    )


def test_run_channel_vs_model_at_tau_produces_comparable_diagnostics():
    model = _make_tiny_model(seed=0)
    input_ids = torch.randint(3, VOCAB_SIZE, (4, LENGTH))
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    result = run_channel_vs_model_at_tau(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        tau=0.5,
        base_seed=42,
        device=torch.device("cpu"),
    )
    assert 0.0 < result.t_mapped < 1.0
    assert result.channel.num_positions == 4 * LENGTH
    assert result.model is not None
    assert result.model.num_positions == result.channel.num_positions
    # Both are valid probability-derived diagnostics.
    assert 0.0 <= result.channel.top1_accuracy <= 1.0
    assert 0.0 <= result.model.top1_accuracy <= 1.0
    assert result.channel.nll >= 0.0
    assert result.model.nll >= 0.0


def test_run_channel_vs_model_at_tau_is_deterministic_given_seed():
    model = _make_tiny_model(seed=0)
    input_ids = torch.randint(3, VOCAB_SIZE, (2, LENGTH))
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    r1 = run_channel_vs_model_at_tau(
        model, input_ids, attention_mask, tau=0.3, base_seed=7,
        device=torch.device("cpu"),
    )
    r2 = run_channel_vs_model_at_tau(
        model, input_ids, attention_mask, tau=0.3, base_seed=7,
        device=torch.device("cpu"),
    )
    assert r1.t_mapped == r2.t_mapped
    assert r1.channel.nll == r2.channel.nll
    assert r1.model.nll == r2.model.nll


def test_run_channel_vs_model_skip_model_posterior_reports_not_run():
    """When a trained checkpoint is unavailable, `skip_model_posterior=True`
    must still run the channel-only computation (using the real
    `_time_reparam`/`_prepare_inputs` from a structurally-correct model
    instance) and report the model side as the literal string "NOT RUN" --
    never a fabricated/zero-filled comparison."""
    input_ids = torch.randint(3, VOCAB_SIZE, (2, LENGTH))
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    model = _make_tiny_model(seed=0)
    result = run_channel_vs_model_at_tau(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        tau=0.5,
        base_seed=1,
        device=torch.device("cpu"),
        skip_model_posterior=True,
    )
    assert result.model is None
    as_dict = result.as_dict()
    assert as_dict["model"] == "NOT RUN"
    assert result.channel.num_positions == 2 * LENGTH
