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
    seq_rep_4,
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
    whitespace-split word maps to a stable integer id (first-seen order)."""

    def __call__(self, text, add_special_tokens=False):
        vocab: dict[str, int] = {}
        ids = []
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab)
            ids.append(vocab[word])
        return {"input_ids": ids}


def test_generated_text_entropy_matches_flm_record_entropy_formula():
    """Matches `flm/metrics.py:306-312`'s `record_entropy` and CorrFlow's
    `eval_genppl_entropy.py` exactly: per-sample entropy (nats, natural log)
    via torch.unique counts + torch.special.entr, averaged across samples --
    NOT pooled across the corpus. Sample 1 is uniform over 4 distinct
    tokens (entropy = ln(4)); sample 2 is a single repeated token
    (entropy = 0). The mean of the two is the expected result -- the pooled
    answer would be neither of these."""
    samples = ["a b c d", "x x x x"]
    result = generated_text_entropy(samples, _FakeTokenizer())
    expected_mean = (math.log(4) + 0.0) / 2
    assert math.isclose(
        result["mean_sample_entropy_nats"], expected_mean, abs_tol=1e-6
    )
    assert result["num_samples_scored"] == 2


def test_generated_text_entropy_single_repeated_token_is_zero():
    """Degenerate/looping output (the same token over and over within a
    sample) must report zero entropy for that sample."""
    samples = ["loop loop loop loop"]
    result = generated_text_entropy(samples, _FakeTokenizer())
    assert result["mean_sample_entropy_nats"] == 0.0


def test_generated_text_entropy_empty_samples_returns_zero_not_a_crash():
    assert generated_text_entropy([], _FakeTokenizer())["mean_sample_entropy_nats"] == 0.0
    assert (
        generated_text_entropy(["", "   "], _FakeTokenizer())["mean_sample_entropy_nats"]
        == 0.0
    )
    assert generated_text_entropy(["", "   "], _FakeTokenizer())["num_samples_scored"] == 0


def test_generated_text_entropy_distinct_from_model_confidence_entropy():
    """Sanity-check the two entropy notions are independent: a model can be
    maximally confident at commit time (entropy_at_commit_positions == 0)
    while still producing lexically diverse text (nonzero sample entropy)."""
    active_mask = torch.tensor([[True, True]])
    one_hot_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    one_hot_b = torch.tensor([0.0, 1.0, 0.0, 0.0])
    p_theta = torch.stack([one_hot_a, one_hot_b]).unsqueeze(0)
    commit_entropies = entropy_at_commit_positions(p_theta, active_mask, commit_size=2)
    assert all(math.isclose(e, 0.0, abs_tol=1e-6) for e in commit_entropies)

    diverse_samples = ["the quick fox jumps high", "a lazy dog sleeps long"]
    text_result = generated_text_entropy(diverse_samples, _FakeTokenizer())
    assert text_result["mean_sample_entropy_nats"] > 1.0


def test_seq_rep_4_no_repeated_4grams_is_zero():
    """A fully non-repetitive sample (every 4-gram distinct) must score
    seq-rep-4 = 0.0 -- Welleck et al. 2020's "no repetition" floor."""
    samples = ["a b c d e f g h"]  # 5 distinct 4-grams, no duplicates
    result = seq_rep_4(samples, _FakeTokenizer())
    assert result["mean_seq_rep_4"] == 0.0
    assert result["num_samples_scored"] == 1


def test_seq_rep_4_fully_looping_sample_approaches_one():
    """A sample that's just one token repeated has only ONE distinct 4-gram
    (all-same-token) out of many total 4-grams -- seq-rep-4 close to 1.0,
    matching the paper's "near-total repetition" regime."""
    samples = ["loop loop loop loop loop loop loop loop loop loop"]
    result = seq_rep_4(samples, _FakeTokenizer())
    # 10 tokens -> 7 four-grams, all identical (loop,loop,loop,loop) -> 1
    # unique out of 7 -> seq-rep-4 = 1 - 1/7
    assert math.isclose(result["mean_seq_rep_4"], 1 - 1 / 7, abs_tol=1e-9)


def test_seq_rep_4_known_partial_repetition_value():
    """Hand-computed partial-repetition case: 'a b a b a b a b' (8 tokens)
    has 5 four-grams: (a,b,a,b), (b,a,b,a), (a,b,a,b), (b,a,b,a), (a,b,a,b)
    -- 2 distinct out of 5 -> seq-rep-4 = 1 - 2/5 = 0.6."""
    samples = ["a b a b a b a b"]
    result = seq_rep_4(samples, _FakeTokenizer())
    assert math.isclose(result["mean_seq_rep_4"], 0.6, abs_tol=1e-9)


def test_seq_rep_4_short_samples_excluded_not_scored_as_zero():
    """Samples under 4 tokens have no 4-grams at all -- must be EXCLUDED
    from the mean (not silently scored 0.0, which would be an unearned
    "no repetition" result for a sequence too short to repeat anything)."""
    samples = ["a b c", "x"]  # both under 4 tokens
    result = seq_rep_4(samples, _FakeTokenizer())
    assert result["num_samples_scored"] == 0
    assert result["mean_seq_rep_4"] == 0.0

    mixed = ["a b c", "a b c d e f g h"]  # one short, one scoreable (rep=0)
    result = seq_rep_4(mixed, _FakeTokenizer())
    assert result["num_samples_scored"] == 1
    assert result["mean_seq_rep_4"] == 0.0
