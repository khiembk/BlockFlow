"""P14 mandatory unit tests (spec section 8): the exact nonempty-Bernoulli
mask distribution -- exhaustive enumeration, impossibility of the zero mask,
sampler/scorer agreement, and numerical stability at extreme logits.
"""
import itertools
import math

import torch

from src.rl.budget_mask_policy import nonempty_bernoulli_logprob, nonempty_bernoulli_sample


def _all_nonempty_masks(n: int):
    for bits in itertools.product([False, True], repeat=n):
        if any(bits):
            yield torch.tensor(bits, dtype=torch.bool)


class TestExhaustiveDistribution:
    def test_probabilities_sum_to_one_for_n_1_to_5(self):
        torch.manual_seed(0)
        for n in range(1, 6):
            logits = torch.randn(n) * 2.0
            total = sum(
                math.exp(float(nonempty_bernoulli_logprob(logits, mask)))
                for mask in _all_nonempty_masks(n)
            )
            assert abs(total - 1.0) < 1e-5, f"n={n}, total={total}"

    def test_zero_mask_raises_not_silently_zero(self):
        logits = torch.randn(4)
        zero_mask = torch.zeros(4, dtype=torch.bool)
        try:
            nonempty_bernoulli_logprob(logits, zero_mask)
            assert False, "expected ValueError for the impossible empty mask"
        except ValueError:
            pass

    def test_sampler_never_produces_empty_mask(self):
        torch.manual_seed(1)
        logits = torch.tensor([-5.0, -5.0, -5.0, -5.0])  # all low-probability
        for _ in range(500):
            mask, _ = nonempty_bernoulli_sample(logits)
            assert bool(mask.any())

    def test_empirical_frequencies_match_exact_probabilities(self):
        torch.manual_seed(2)
        n = 3
        logits = torch.tensor([0.5, -0.3, 1.2])
        exact = {
            tuple(mask.tolist()): math.exp(float(nonempty_bernoulli_logprob(logits, mask)))
            for mask in _all_nonempty_masks(n)
        }
        counts = {k: 0 for k in exact}
        num_samples = 20000
        rng = torch.Generator().manual_seed(123)
        for _ in range(num_samples):
            mask, _ = nonempty_bernoulli_sample(logits, generator=rng)
            counts[tuple(mask.tolist())] += 1
        for key, exact_p in exact.items():
            empirical_p = counts[key] / num_samples
            assert abs(empirical_p - exact_p) < 0.02, (key, empirical_p, exact_p)

    def test_old_logprob_equals_recomputed_logprob(self):
        torch.manual_seed(3)
        logits = torch.randn(5)
        mask, sampled_logprob = nonempty_bernoulli_sample(logits)
        recomputed = nonempty_bernoulli_logprob(logits, mask)
        assert torch.allclose(sampled_logprob, recomputed, atol=1e-6)

    def test_n_equals_1_is_deterministic_with_zero_logprob(self):
        logits = torch.tensor([3.7])
        mask, logprob = nonempty_bernoulli_sample(logits)
        assert mask.tolist() == [True]
        assert abs(float(logprob)) < 1e-6


class TestNumericalStability:
    def test_finite_gradients_for_extreme_logits(self):
        for value in (30.0, -30.0, -80.0):
            logits = torch.full((4,), value, requires_grad=True)
            mask = torch.tensor([True, False, False, False])
            logprob = nonempty_bernoulli_logprob(logits, mask)
            assert torch.isfinite(logprob)
            logprob.backward()
            assert torch.isfinite(logits.grad).all()

    def test_mixed_extreme_logits_sampler_is_finite(self):
        torch.manual_seed(4)
        logits = torch.tensor([30.0, -80.0, -30.0, 0.0])
        for _ in range(100):
            mask, logprob = nonempty_bernoulli_sample(logits)
            assert torch.isfinite(logprob)
            assert bool(mask.any())

    def test_log_prob_finite_for_all_very_negative_logits(self):
        # Every position individually has near-zero probability of success;
        # the conditioned-on-nonempty distribution must still be a proper,
        # numerically stable distribution (this is exactly the "avoid
        # rejection loops when predicted probabilities become small" case).
        logits = torch.full((6,), -40.0)
        mask = torch.zeros(6, dtype=torch.bool)
        mask[0] = True
        logprob = nonempty_bernoulli_logprob(logits, mask)
        assert torch.isfinite(logprob)
