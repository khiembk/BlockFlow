"""P14a mandatory tests: Gpt2SmallScorer per-row zero-valid-token fix, and
the new lm1b_quality_entropy_floor reward across degenerate/natural text
patterns. All NLL values here are SYNTHETIC fixtures (either a hand-rolled
fake scorer or a tiny from-scratch model), explicitly labeled as such --
none of these tests download or run the real GPT-2 model.
"""
import torch

from src.rl.budget_rewards import (
    DEFAULT_H_FLOOR,
    UNSCORABLE_NLL,
    Gpt2SmallScorer,
    compute_lm1b_quality_entropy_floor_reward,
    resolve_special_ids_including_unk,
)


def _fake_episode(raw_full_ids, decoded_text):
    return type("FakeEpisode", (), {"raw_full_ids": raw_full_ids, "decoded_text": decoded_text})()


class _FixedNLLScorer:
    """Synthetic NLL fixture: returns a caller-supplied fixed NLL for any
    non-empty text, UNSCORABLE_NLL for empty/whitespace-only text (mirrors
    the real scorer's empty-text convention without needing it)."""

    def __init__(self, nll=3.0):
        self.nll = nll

    def mean_nll_batch(self, texts):
        return [self.nll if (t and t.strip()) else UNSCORABLE_NLL for t in texts]


class TestGpt2SmallScorerPerRowZeroValidTokenFix:
    """The exact bug this fix targets: a one-token row's shifted label_mask
    is fully zero (nothing to predict), but the OLD implementation only
    checked this via the batch-level padded shape, not per row -- a
    one-token row batched alongside a longer row fell through with
    `valid_counts.clamp_min(1)` silently flooring its divisor to 1, giving
    a FALSE near-zero NLL (`0.0`) instead of being flagged UNSCORABLE."""

    def _build_scorer(self):
        from transformers import AutoTokenizer

        class _TinyModel(torch.nn.Module):
            def __init__(self, vocab_size=30):
                super().__init__()
                self.vocab_size = vocab_size

            def forward(self, input_ids, attention_mask=None):
                B, L = input_ids.shape
                logits = torch.zeros(B, L, self.vocab_size)
                logits[..., 1] = 10.0  # always confidently predicts token id 1
                return type("Out", (), {"logits": logits})()

        scorer = Gpt2SmallScorer.__new__(Gpt2SmallScorer)
        scorer.device = "cpu"
        scorer.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if scorer.tokenizer.pad_token_id is None:
            scorer.tokenizer.pad_token = scorer.tokenizer.eos_token
        scorer.model = _TinyModel(vocab_size=scorer.tokenizer.vocab_size + 10)
        return scorer

    def test_one_token_row_alone_is_unscorable(self):
        scorer = self._build_scorer()
        results = scorer.mean_nll_batch(["a"])
        assert results[0] == UNSCORABLE_NLL

    def test_one_token_row_beside_longer_row_is_still_unscorable(self):
        scorer = self._build_scorer()
        results = scorer.mean_nll_batch(["a", "the quick brown fox jumps over the lazy dog today"])
        # The one-token row must be UNSCORABLE regardless of what else is in
        # the batch -- this is exactly the scenario the old per-batch-shape
        # check missed.
        assert results[0] == UNSCORABLE_NLL
        assert results[1] != UNSCORABLE_NLL
        assert torch.isfinite(torch.tensor(results[1]))

    def test_multiple_one_token_rows_all_unscorable_beside_longer_rows(self):
        scorer = self._build_scorer()
        texts = ["a", "the quick brown fox jumps over the lazy dog today", "b", "c"]
        results = scorer.mean_nll_batch(texts)
        assert results[0] == UNSCORABLE_NLL
        assert results[2] == UNSCORABLE_NLL
        assert results[3] == UNSCORABLE_NLL
        assert results[1] != UNSCORABLE_NLL

    def test_empty_and_whitespace_only_still_unscorable(self):
        scorer = self._build_scorer()
        results = scorer.mean_nll_batch(["", "   ", "real text here with several words"])
        assert results[0] == UNSCORABLE_NLL
        assert results[1] == UNSCORABLE_NLL
        assert results[2] != UNSCORABLE_NLL


class TestQualityEntropyFloorRewardAcrossPatterns:
    """Per-sequence diversity patterns the floor reward must handle
    correctly. Uses a synthetic fixed-NLL scorer throughout (labeled) so
    these tests isolate the entropy/rep4 arithmetic from GPT-2 itself."""

    @classmethod
    def setup_class(cls):
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        cls.special_ids = resolve_special_ids_including_unk(cls.tok)
        cls.sep_id = cls.tok.sep_token_id

    def _reward_for_text(self, text, scorer=None, raw_ids=None):
        scorer = scorer or _FixedNLLScorer(nll=3.0)
        if raw_ids is None:
            token_ids = self.tok(text, add_special_tokens=False)["input_ids"]
            raw_ids = [self.tok.cls_token_id] + token_ids
        episode = _fake_episode(raw_ids, text)
        return compute_lm1b_quality_entropy_floor_reward(episode, scorer, self.special_ids, sep_id=self.sep_id)

    def test_repeated_hyphens_is_degenerate(self):
        text = "- " * 120
        result = self._reward_for_text(text)
        assert result["h"] < 0.1
        assert result["rep4"] > 0.9

    def test_16_token_cycle_is_flagged_repetitive(self):
        word_ids = self.tok("the quick brown fox eats pizza on tuesday with friends", add_special_tokens=False)["input_ids"]
        base_ids = (word_ids * 3)[:16]
        assert len(base_ids) == 16
        raw_ids = [self.tok.cls_token_id] + base_ids * 8  # 128 tokens of period-16 cycling
        result = self._reward_for_text(None, raw_ids=raw_ids)
        assert result["rep4"] > 0.7  # a short period repeated many times is highly 4-gram-repetitive

    def test_32_token_cycle_is_flagged_repetitive(self):
        word_ids = self.tok(
            "the quick brown fox eats pizza on tuesday with friends while reading books about history and science",
            add_special_tokens=False,
        )["input_ids"]
        base_ids = (word_ids * 2)[:32]
        assert len(base_ids) == 32
        raw_ids = [self.tok.cls_token_id] + base_ids * 4  # 128 tokens of period-32 cycling
        result = self._reward_for_text(None, raw_ids=raw_ids)
        assert result["rep4"] > 0.5

    def test_two_words_plus_many_sep_has_near_zero_h_fixed_ceiling(self):
        word_ids = self.tok("hello world", add_special_tokens=False)["input_ids"]
        raw_ids = [self.tok.cls_token_id] + word_ids + [self.tok.sep_token_id] * 100
        result = self._reward_for_text(None, raw_ids=raw_ids)
        # Only 2 valid (non-special) tokens survive out of 100+ -- the FIXED
        # log(127) ceiling means h stays tiny even though those 2 tokens
        # are themselves distinct (unlike the legacy ratio, which would
        # report 1.0 here since valid_length<2 is false but ceiling would
        # be log(2), not log(127)).
        assert result["valid_length"] == 2
        assert result["h"] < 0.15
        assert result["num_sep_in_continuation"] == 100

    def test_empty_output_gets_penalty_not_bonus(self):
        result = self._reward_for_text("", raw_ids=[self.tok.cls_token_id])
        assert result["mean_nll"] == UNSCORABLE_NLL
        assert result["h"] == 0.0
        assert result["below_min_valid_length"] is True
        # No entropy/rep4 BONUS on top -- the h=0 term contributes its full
        # penalty (lambda_h * h_floor), not a positive offset.
        expected = -UNSCORABLE_NLL - 8.0 * max(0.0, DEFAULT_H_FLOOR - 0.0) - 6.0 * 0.0
        assert abs(result["reward"] - expected) < 1e-6

    def test_one_token_output_gets_h_zero(self):
        token_id = self.tok("hello", add_special_tokens=False)["input_ids"]
        raw_ids = [self.tok.cls_token_id] + token_id
        result = self._reward_for_text("hello", raw_ids=raw_ids)
        assert result["valid_length"] == 1
        assert result["h"] == 0.0
        assert result["below_min_valid_length"] is True

    def test_natural_text_scores_better_than_degenerate(self):
        natural = (
            "the president announced new economic policies today while markets "
            "reacted positively to trade negotiations across several countries"
        )
        natural_result = self._reward_for_text(natural)
        degenerate_result = self._reward_for_text("- " * 120)
        assert natural_result["h"] > degenerate_result["h"]
        assert natural_result["rep4"] < degenerate_result["rep4"]
        assert natural_result["reward"] > degenerate_result["reward"]

    def test_duplicate_paragraphs_across_seeds_give_identical_per_sequence_score(self):
        """Explicitly distinguishes PER-SEQUENCE diversity (what this
        reward measures) from ACROSS-SAMPLE diversity (population-level
        duplication across multiple generated samples, e.g. "did seed 7 and
        seed 42 generate the exact same paragraph" -- NOT something a
        per-episode reward can see, since it only ever looks at one episode
        at a time). Two identical paragraphs -- as if generated by two
        different seeds -- deterministically get the SAME per-sequence
        score; that sameness is correct, not a failure to detect
        duplication. Across-sample duplication must be caught separately
        (e.g. "unique_decoded_fraction" / "most_frequent_output_share" in
        the P14a evaluation report), not by this reward."""
        paragraph = (
            "scientists discovered a new species of fish living near volcanic "
            "vents deep in the pacific ocean according to recent reports"
        )
        result_seed_a = self._reward_for_text(paragraph)
        result_seed_b = self._reward_for_text(paragraph)  # "generated by a different seed" -- same text
        assert result_seed_a["h"] == result_seed_b["h"]
        assert result_seed_a["rep4"] == result_seed_b["rep4"]
        assert result_seed_a["reward"] == result_seed_b["reward"]

    def test_lambda_and_floor_constants_are_configurable(self):
        text = "- " * 120
        r1 = self._reward_for_text(text, scorer=_FixedNLLScorer(nll=1.0))
        episode = _fake_episode([self.tok.cls_token_id] + self.tok(text, add_special_tokens=False)["input_ids"], text)
        r2 = compute_lm1b_quality_entropy_floor_reward(
            episode, _FixedNLLScorer(nll=1.0), self.special_ids, sep_id=self.sep_id,
            lambda_h=1.0, h_floor=0.5, lambda_rep4=0.5,
        )
        assert r1["reward"] != r2["reward"]
        assert r2["lambda_h"] == 1.0
        assert r2["h_floor"] == 0.5
        assert r2["lambda_rep4"] == 0.5

    def test_min_valid_length_is_configurable_and_reported(self):
        word_ids = self.tok("hello world foo", add_special_tokens=False)["input_ids"]
        raw_ids = [self.tok.cls_token_id] + word_ids
        episode = _fake_episode(raw_ids, "hello world foo")
        result = compute_lm1b_quality_entropy_floor_reward(
            episode, _FixedNLLScorer(nll=3.0), self.special_ids, sep_id=self.sep_id, min_valid_length=5,
        )
        assert result["valid_length"] == 3
        assert result["below_min_valid_length"] is True  # 3 < 5
        assert result["min_valid_length"] == 5

    def test_no_cost_term_in_formula(self):
        import inspect

        from src.rl import budget_rewards as mod

        source = inspect.getsource(mod.compute_lm1b_quality_entropy_floor_reward)
        assert "cost" not in source.lower()


class TestResolveSpecialIdsIncludingUnk:
    def test_includes_unk_in_addition_to_registered_specials(self):
        from transformers import AutoTokenizer
        from scripts.eval.generate_samples_setflow import resolve_special_ids

        tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        base = resolve_special_ids(tok)
        with_unk = resolve_special_ids_including_unk(tok)
        assert tok.unk_token_id not in base or tok.unk_token_id in with_unk
        assert tok.unk_token_id in with_unk
        assert base.issubset(with_unk)

    def test_extra_ids_are_unioned_in(self):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("bert-base-uncased")
        result = resolve_special_ids_including_unk(tok, extra_ids={99999})
        assert 99999 in result
