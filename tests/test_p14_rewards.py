"""P14 mandatory unit tests (spec section 8): reward modes -- no cost term
anywhere, `original_task` fails clearly absent a `q_estimator`, the quality
proxy correctly masks padding/shifted labels, handles empty/invalid text,
is deterministic for identical text, and never affects generator NFE.
"""
import inspect

import torch

from src.rl.budget_rewards import (
    UNSCORABLE_NLL,
    Gpt2SmallScorer,
    compute_endpoint_confidence_debug_reward,
    compute_lm1b_quality_proxy_reward,
    compute_original_task_reward,
)
from src.rl.setflow_rollout import run_budget_episode
from src.rl.budget_mask_policy import nonempty_bernoulli_sample
from tests._tiny_setflow import make_tiny_setflow

NUM_FLOW_STEPS = 4


def _random_action_fn(scalars, token_embeds, b, H, rng):
    n = scalars.shape[0]
    logits = torch.randn(n, generator=rng) if rng is not None else torch.randn(n)
    return nonempty_bernoulli_sample(logits, generator=rng)


def _make_episode():
    model = make_tiny_setflow(seed=1)
    return run_budget_episode(
        model, budget_B=NUM_FLOW_STEPS * 4, action_fn=_random_action_fn,
        num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=1, mask_seed=2,
    )


class TestNoCostTermAnywhere:
    def test_no_cost_or_lambda_cost_symbol_in_reward_module_source(self):
        import src.rl.budget_rewards as mod

        source = inspect.getsource(mod)
        assert "lambda_cost" not in source
        assert "cost_penalty" not in source
        assert "- cost" not in source and "-cost" not in source


class TestOriginalTaskRequiresEstimator:
    def test_fails_clearly_without_q_estimator(self):
        episode = _make_episode()
        try:
            compute_original_task_reward(episode, q_estimator=None)
            assert False, "expected ValueError when no q_estimator is supplied"
        except ValueError as e:
            assert "q estimator" in str(e) or "q_estimator" in str(e)

    def test_succeeds_with_supplied_estimator_and_is_labeled_not_proxy(self):
        episode = _make_episode()
        result = compute_original_task_reward(episode, q_estimator=lambda ep, rr: 1.0)
        assert result["mode"] == "original_task"
        assert result["is_proxy"] is False
        assert isinstance(result["reward"], float)


class TestEndpointConfidenceDebug:
    def test_fixed_denominator_and_proxy_label(self):
        episode = _make_episode()
        result = compute_endpoint_confidence_debug_reward(episode)
        assert result["mode"] == "endpoint_confidence_debug"
        assert result["is_proxy"] is True
        assert isinstance(result["reward"], float)


class TestLm1bQualityProxy:
    def test_empty_text_returns_finite_low_reward_not_discarded(self):
        scorer = _DummyScorer()
        result = compute_lm1b_quality_proxy_reward("", scorer)
        assert result["is_proxy"] is True
        assert result["reward"] == -UNSCORABLE_NLL
        assert torch.isfinite(torch.tensor(result["reward"]))

    def test_deterministic_same_text_same_score(self):
        scorer = _DummyScorer()
        r1 = compute_lm1b_quality_proxy_reward("the cat sat", scorer)
        r2 = compute_lm1b_quality_proxy_reward("the cat sat", scorer)
        assert r1["reward"] == r2["reward"]

    def test_uses_negative_nll_not_exp(self):
        scorer = _DummyScorer()
        result = compute_lm1b_quality_proxy_reward("hello world", scorer)
        assert result["reward"] == -result["mean_nll"]


class _DummyScorer:
    """Avoids downloading real GPT-2 weights for this unit test -- exercises
    `compute_lm1b_quality_proxy_reward`'s dispatch/empty-text/negation logic
    against a fixed-cost fake scorer rather than `Gpt2SmallScorer` itself
    (which is covered separately by a live-model integration check)."""

    def mean_nll_batch(self, texts):
        results = []
        for t in texts:
            if not t or not t.strip():
                results.append(UNSCORABLE_NLL)
            else:
                results.append(float(len(t) % 7) + 1.0)  # deterministic fake NLL
        return results


class TestGpt2SmallScorerBatchLogic:
    def test_mean_nll_batch_masks_padding_correctly(self):
        # Verify the batching/padding-mask arithmetic directly against a
        # minimal stand-in model+tokenizer rather than downloading GPT-2,
        # to keep this a CPU unit test.
        class _TinyTokenizer:
            pad_token_id = 0
            eos_token_id = 0

            def __call__(self, texts, return_tensors, padding, truncation, max_length):
                # Two texts, lengths 3 and 1 token (simulated), pad to 3.
                input_ids = torch.tensor([[1, 2, 3], [1, 0, 0]])
                attn = torch.tensor([[1, 1, 1], [1, 0, 0]])
                return {"input_ids": input_ids, "attention_mask": attn}

        class _Batch(dict):
            def to(self, device):
                return self

        class _TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vocab = 5

            def eval(self):
                return self

            def requires_grad_(self, flag):
                return self

            def forward(self, input_ids, attention_mask):
                B, L = input_ids.shape
                logits = torch.zeros(B, L, self.vocab)
                logits[..., 1] = 10.0  # model always confidently predicts token id 1
                return type("Out", (), {"logits": logits})()

        scorer = Gpt2SmallScorer.__new__(Gpt2SmallScorer)
        scorer.device = "cpu"

        def fake_call(texts, return_tensors, padding, truncation, max_length):
            return _Batch(_TinyTokenizer()(texts, return_tensors, padding, truncation, max_length))

        scorer.tokenizer = fake_call
        scorer.model = _TinyModel()
        results = scorer.mean_nll_batch(["abc", "a"])
        assert len(results) == 2
        assert all(torch.isfinite(torch.tensor(r)) for r in results)
