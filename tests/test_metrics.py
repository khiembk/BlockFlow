"""Correctness checks for `src/tasks/metrics.py`'s `Entropy` metric (added for
per-4k-step LM1B eval logging): a uniform categorical distribution's entropy
is log(vocab_size); a one-hot (zero-temperature) distribution's entropy is 0;
masking via `tokens_mask` matches the weighting convention already used by
`NLL`/`BPD`/`Perplexity`.
"""

import math

import torch

from src.tasks.metrics import Entropy


def test_uniform_distribution_entropy_equals_log_vocab_size():
    vocab_size = 20
    batch, length = 2, 5
    log_probs = torch.full((batch, length, vocab_size), -math.log(vocab_size))
    tokens_mask = torch.ones(batch, length)

    metric = Entropy()
    metric.update({"denoiser_output": log_probs, "tokens_mask": tokens_mask}, None)
    assert torch.isclose(
        metric.compute(), torch.tensor(math.log(vocab_size)), atol=1e-5
    )


def test_one_hot_distribution_entropy_is_zero():
    vocab_size = 20
    batch, length = 2, 5
    logits = torch.full((batch, length, vocab_size), -1e9)
    logits[..., 0] = 0.0
    log_probs = logits.log_softmax(dim=-1)
    tokens_mask = torch.ones(batch, length)

    metric = Entropy()
    metric.update({"denoiser_output": log_probs, "tokens_mask": tokens_mask}, None)
    assert torch.isclose(metric.compute(), torch.tensor(0.0), atol=1e-4)


def test_masked_positions_are_excluded():
    """Only `tokens_mask`-weighted positions should contribute -- a uniform
    (high-entropy) scored position and a one-hot (zero-entropy) masked-out
    position must average to the uniform value alone, not a blend."""
    vocab_size = 20
    log_probs = torch.stack(
        [
            torch.full((vocab_size,), -math.log(vocab_size)),  # uniform, scored
            torch.log_softmax(
                torch.tensor([0.0] + [-1e9] * (vocab_size - 1)), dim=-1
            ),  # one-hot, masked out
        ]
    ).unsqueeze(0)
    tokens_mask = torch.tensor([[1.0, 0.0]])

    metric = Entropy()
    metric.update({"denoiser_output": log_probs, "tokens_mask": tokens_mask}, None)
    assert torch.isclose(
        metric.compute(), torch.tensor(math.log(vocab_size)), atol=1e-4
    )


def test_accumulates_across_multiple_updates():
    vocab_size = 4
    log_probs_a = torch.full((1, 3, vocab_size), -math.log(vocab_size))
    log_probs_b = torch.log_softmax(
        torch.tensor([0.0] + [-1e9] * (vocab_size - 1)), dim=-1
    ).expand(1, 3, vocab_size)
    mask = torch.ones(1, 3)

    metric = Entropy()
    metric.update({"denoiser_output": log_probs_a, "tokens_mask": mask}, None)
    metric.update({"denoiser_output": log_probs_b, "tokens_mask": mask}, None)
    # Equal-weight mix of log(V) and 0 -> log(V) / 2
    assert torch.isclose(
        metric.compute(), torch.tensor(math.log(vocab_size) / 2), atol=1e-4
    )
