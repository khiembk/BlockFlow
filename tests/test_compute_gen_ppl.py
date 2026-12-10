"""Correctness checks for `scripts/eval/compute_gen_ppl.py`'s scoring loop.
Uses a tiny, randomly-initialized GPT2 (real `gpt2` tokenizer vocab, no
pretrained weights downloaded) so this stays fast and network-independent --
`compute_gen_ppl`'s own real-weight (`gpt2-large`) loading path is exercised
only via the CLI/manual runs documented in docs/blockflow_periodic_real_eval.md,
not here.
"""

import math

import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from scripts.eval.compute_gen_ppl import score_samples_with_model


def _tiny_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_embd=8,
        n_layer=1,
        n_head=1,
        n_positions=64,
    )
    torch.manual_seed(0)
    model = GPT2LMHeadModel(config)
    return model, tokenizer


def test_scores_nonempty_samples_and_reports_finite_ppl():
    model, tokenizer = _tiny_model_and_tokenizer()
    samples = ["the quick brown fox jumps over the lazy dog", "hello world"]
    result = score_samples_with_model(samples, model, tokenizer, device="cpu")

    assert result["num_samples_scored"] == 2
    assert result["num_skipped_empty_or_single_token"] == 0
    assert math.isfinite(result["gen_ppl"])
    assert result["gen_ppl"] > 0
    assert len(result["per_sample_nll"]) == 2
    assert math.isclose(
        result["gen_ppl"], math.exp(result["mean_nll"]), rel_tol=1e-6
    )


def test_single_token_samples_are_skipped_not_crashed():
    model, tokenizer = _tiny_model_and_tokenizer()
    # A single BOS/short token encodes to length 1 -- cannot teacher-force
    # next-token prediction (needs >= 2 tokens); must be skipped cleanly.
    samples = ["a", "the quick brown fox jumps over the lazy dog and keeps going"]
    result = score_samples_with_model(samples, model, tokenizer, device="cpu")
    total = result["num_samples_scored"] + result["num_skipped_empty_or_single_token"]
    assert total == 2
    assert result["gen_ppl"] is not None


def test_all_single_token_samples_returns_none_not_a_crash():
    model, tokenizer = _tiny_model_and_tokenizer()
    result = score_samples_with_model(["a"], model, tokenizer, device="cpu")
    assert result["num_samples_scored"] == 0
    assert result["gen_ppl"] is None
    assert result["mean_nll"] is None
