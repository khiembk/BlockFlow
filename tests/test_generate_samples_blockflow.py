"""Correctness checks for `scripts/eval/generate_samples_blockflow.py`'s
checkpoint-loading helpers, used by the MAUVE evaluation pipeline
(docs/blockflow_mauve_eval.md). Deliberately does NOT depend on a real
LM1B-scale checkpoint (slow, environment-specific) -- builds a tiny
`AdaptiveBlockFlow` with the same structural conventions and round-trips a
synthetic composer-style checkpoint through it.
"""

import math

import torch

from scripts.eval.generate_samples_blockflow import (
    entropy_at_commit_positions,
    generated_text_entropy,
    load_composer_checkpoint_into_model,
    strip_composer_model_prefix,
)
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB_SIZE = 20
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
    return AdaptiveBlockFlow(config, tokenizer=object())


def test_strip_composer_model_prefix():
    raw = {
        "model.backbone.vocab_embed.embedding": torch.zeros(1),
        "model.backbone.sigma_map.mlp.0.weight": torch.zeros(1),
        "not_prefixed.should_be_dropped": torch.zeros(1),
    }
    stripped = strip_composer_model_prefix(raw)
    assert set(stripped.keys()) == {
        "backbone.vocab_embed.embedding",
        "backbone.sigma_map.mlp.0.weight",
    }


def test_composer_checkpoint_round_trip_loads_with_no_missing_or_unexpected_keys(
    tmp_path,
):
    source_model = _make_tiny_model(seed=0)
    composer_style_state_dict = {
        f"model.{k}": v for k, v in source_model.state_dict().items()
    }
    fake_ckpt = {"state": {"model": composer_style_state_dict}}
    ckpt_path = tmp_path / "fake-rank0.pt"
    torch.save(fake_ckpt, ckpt_path)

    target_model = _make_tiny_model(seed=999)  # different init -- must get overwritten
    target_model, missing, unexpected, ckpt = load_composer_checkpoint_into_model(
        target_model, str(ckpt_path)
    )

    assert missing == []
    assert unexpected == []
    for (name_a, p_a), (name_b, p_b) in zip(
        source_model.named_parameters(), target_model.named_parameters()
    ):
        assert name_a == name_b
        assert torch.equal(p_a, p_b), f"{name_a} did not round-trip correctly"


def test_mismatched_checkpoint_reports_nonempty_missing_or_unexpected_keys(tmp_path):
    """A checkpoint built from a DIFFERENT architecture (extra/missing layer)
    must surface non-empty `missing`/`unexpected` key lists rather than
    silently loading a wrong/partial state -- this is exactly the failure
    mode `generate_samples_blockflow.py`'s `assert not missing_keys and not
    unexpected_keys` is meant to catch before ever reporting a generation
    result."""
    source_model = _make_tiny_model(seed=0)
    composer_style_state_dict = {
        f"model.{k}": v
        for k, v in source_model.state_dict().items()
        if "blocks.0" not in k  # drop an entire layer's worth of keys
    }
    composer_style_state_dict["model.backbone.totally_unexpected_param"] = (
        torch.zeros(1)
    )
    fake_ckpt = {"state": {"model": composer_style_state_dict}}
    ckpt_path = tmp_path / "mismatched-rank0.pt"
    torch.save(fake_ckpt, ckpt_path)

    target_model = _make_tiny_model(seed=1)
    _, missing, unexpected, _ = load_composer_checkpoint_into_model(
        target_model, str(ckpt_path)
    )
    assert len(missing) > 0
    assert "backbone.totally_unexpected_param" in unexpected


def test_entropy_at_commit_positions_replicates_generates_own_selection():
    """`entropy_at_commit_positions` must select exactly the same positions
    `AdaptiveBlockFlow.generate` itself commits (`active_positions[:commit_size]`,
    canvas order) -- not teacher-forced entropy, not every active position."""
    vocab_size = 4
    active_mask = torch.tensor([[False, True, True, True, True, False]])
    commit_size = 2
    uniform = torch.full((vocab_size,), 1.0 / vocab_size)
    one_hot = torch.tensor([1.0, 0.0, 0.0, 0.0])
    p_theta = torch.stack(
        [one_hot, uniform, uniform, one_hot, one_hot, uniform]
    ).unsqueeze(0)

    entropies = entropy_at_commit_positions(p_theta, active_mask, commit_size)

    # active positions in canvas order: [1, 2, 3, 4]; commit_size=2 -> [1, 2]
    # (both uniform) -- NOT positions 3/4 (one_hot, would give ~0 entropy).
    assert len(entropies) == 2
    for e in entropies:
        assert math.isclose(e, math.log(vocab_size), abs_tol=1e-5)


def test_entropy_at_commit_positions_empty_when_no_active():
    p_theta = torch.rand(1, 3, 5).softmax(dim=-1)
    active_mask = torch.zeros(1, 3, dtype=torch.bool)
    assert entropy_at_commit_positions(p_theta, active_mask, commit_size=2) == []


class _FakeTokenizer:
    """Deterministic whitespace tokenizer for testing `generated_text_entropy`
    without requiring a real HF tokenizer download/cache -- each unique
    whitespace-split word stands in for a token id (Counter works fine over
    strings, this only exercises the entropy formula / per-sample-averaging
    logic, not real subword tokenization semantics)."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_generated_text_entropy_is_per_sample_then_averaged_not_pooled():
    """Matches this project's established convention
    (CorrFlow/src/baselines/gpt2_owt/eval_genppl_entropy.py): entropy over
    EACH sample's own token-count distribution, THEN averaged across
    samples -- NOT pooled into one corpus-wide distribution. Sample 1 is
    uniform over 4 distinct tokens (entropy = log(4)); sample 2 is a single
    repeated token (entropy = 0). The pooled-corpus answer would be neither
    of these -- confirms the per-sample-then-average semantics directly."""
    samples = ["a b c d", "x x x x"]
    result = generated_text_entropy(samples, _FakeTokenizer())
    expected_mean = (math.log(4) + 0.0) / 2
    assert math.isclose(
        result["mean_text_entropy_nats"], expected_mean, abs_tol=1e-9
    )
    assert result["num_samples_scored"] == 2


def test_generated_text_entropy_single_repeated_token_is_zero():
    """Degenerate/looping output (the same token over and over within a
    sample) must report zero entropy for that sample -- this is exactly the
    intra-sample repetition failure mode the per-sample convention is meant
    to catch, which a pooled corpus-wide statistic can mask. The normalized
    ratio must also be 0 (not 1.0 or undefined) -- a repeated-token sample
    has achieved none of its length-based entropy ceiling."""
    samples = ["loop loop loop loop"]
    result = generated_text_entropy(samples, _FakeTokenizer())
    assert result["mean_text_entropy_nats"] == 0.0
    assert result["mean_text_entropy_normalized"] == 0.0


def test_generated_text_entropy_normalized_is_length_invariant_fair_comparison():
    """The raw nats number is NOT comparable across settings with different
    average generated lengths (a shorter-generating setting has a lower
    entropy ceiling, log(length), purely mechanically). The NORMALIZED ratio
    (entropy / log(length)) fixes this: two samples of very different length
    that are BOTH fully non-repetitive (every token distinct) must both
    score a normalized ratio of 1.0, even though their raw nats differ
    substantially -- this is the fair, length-invariant comparison metric."""
    short_fully_diverse = "a b c d"  # 4 distinct tokens, length 4
    long_fully_diverse = "a b c d e f g h i j"  # 10 distinct tokens, length 10
    result = generated_text_entropy(
        [short_fully_diverse, long_fully_diverse], _FakeTokenizer()
    )
    # Raw nats clearly differ (log(4) != log(10)) -- normalized ratio is 1.0
    # for both, so the mean normalized ratio is exactly 1.0.
    assert math.isclose(result["mean_text_entropy_normalized"], 1.0, abs_tol=1e-9)
    assert not math.isclose(math.log(4), math.log(10), abs_tol=1e-3)


def test_generated_text_entropy_length_one_sample_is_perfect_ratio_not_undefined():
    """A single-token sample has a trivial ceiling (log(1)=0, nothing to
    repeat) -- must report ratio 1.0, not crash on a 0/0 division."""
    result = generated_text_entropy(["onlyoneword"], _FakeTokenizer())
    assert result["mean_text_entropy_normalized"] == 1.0


def test_generated_text_entropy_empty_samples_returns_zero_not_a_crash():
    assert generated_text_entropy([], _FakeTokenizer())["mean_text_entropy_nats"] == 0.0
    assert (
        generated_text_entropy(["", "   "], _FakeTokenizer())["mean_text_entropy_nats"]
        == 0.0
    )
    assert generated_text_entropy(["", "   "], _FakeTokenizer())["num_samples_scored"] == 0


def test_generated_text_entropy_distinct_from_model_confidence_entropy():
    """Sanity-check the two entropy notions are independent: a model can be
    maximally confident at commit time (entropy_at_commit_positions == 0)
    while still producing lexically diverse text (nonzero text entropy)."""
    vocab_size = 4
    active_mask = torch.tensor([[True, True]])
    one_hot_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    one_hot_b = torch.tensor([0.0, 1.0, 0.0, 0.0])
    p_theta = torch.stack([one_hot_a, one_hot_b]).unsqueeze(0)
    commit_entropies = entropy_at_commit_positions(p_theta, active_mask, commit_size=2)
    assert all(math.isclose(e, 0.0, abs_tol=1e-6) for e in commit_entropies)

    diverse_samples = ["the quick fox jumps high", "a lazy dog sleeps long"]
    text_result = generated_text_entropy(diverse_samples, _FakeTokenizer())
    assert text_result["mean_text_entropy_nats"] > 1.0
