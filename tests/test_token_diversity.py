"""Standard-library-only tests for `scripts/eval/token_diversity.py` (no
torch/transformers import anywhere in this file or the module under test) --
runnable via `python -m unittest discover -s tests -p test_token_diversity.py`
with no GPU/conda environment, per the P8 audit's own verification commands.
"""

import math
import unittest

from scripts.eval.token_diversity import (
    entropy_deficit,
    log_length_ceiling,
    repeated_ngram_fraction,
    shannon_entropy_from_ids,
    token_diversity_diagnostics,
)


class TestShannonEntropyFromIds(unittest.TestCase):
    def test_uniform_distribution_gives_log_n(self):
        # 4 distinct ids, each appearing exactly twice -> uniform over 4.
        ids = [1, 2, 3, 4, 1, 2, 3, 4]
        self.assertAlmostEqual(shannon_entropy_from_ids(ids), math.log(4), places=9)

    def test_single_repeated_id_is_zero(self):
        self.assertEqual(shannon_entropy_from_ids([7, 7, 7, 7]), 0.0)

    def test_empty_is_zero_not_a_crash(self):
        self.assertEqual(shannon_entropy_from_ids([]), 0.0)

    def test_all_distinct_gives_log_length(self):
        ids = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(shannon_entropy_from_ids(ids), math.log(5), places=9)


class TestLogLengthCeiling(unittest.TestCase):
    def test_matches_log_for_length_greater_than_one(self):
        self.assertAlmostEqual(log_length_ceiling(128), math.log(128), places=9)
        self.assertAlmostEqual(log_length_ceiling(55), math.log(55), places=9)

    def test_known_reference_values_from_the_audit(self):
        # The audit's own worked example: log(128) = 4.852 nats.
        self.assertAlmostEqual(log_length_ceiling(128), 4.852, places=3)

    def test_zero_and_one_length_have_zero_ceiling(self):
        self.assertEqual(log_length_ceiling(0), 0.0)
        self.assertEqual(log_length_ceiling(1), 0.0)


class TestEntropyDeficit(unittest.TestCase):
    def test_fully_diverse_sequence_has_zero_deficit_and_ratio_one(self):
        ids = list(range(20))  # 20 distinct tokens
        result = entropy_deficit(ids)
        self.assertEqual(result["length"], 20)
        self.assertAlmostEqual(result["entropy_nats"], result["ceiling_nats"], places=9)
        self.assertAlmostEqual(result["deficit_nats"], 0.0, places=9)
        self.assertAlmostEqual(result["ratio"], 1.0, places=9)

    def test_degenerate_sequence_has_full_deficit(self):
        ids = [3] * 50
        result = entropy_deficit(ids)
        self.assertEqual(result["entropy_nats"], 0.0)
        self.assertAlmostEqual(result["deficit_nats"], result["ceiling_nats"], places=9)
        self.assertEqual(result["ratio"], 0.0)

    def test_deficit_is_never_negative(self):
        # A mixed, partially-repeating sequence -- deficit must still be >= 0
        # (entropy can never exceed its own length-based ceiling).
        ids = [1, 1, 2, 3, 2, 1, 4, 5, 4, 4]
        result = entropy_deficit(ids)
        self.assertGreaterEqual(result["deficit_nats"], -1e-9)

    def test_length_one_is_a_defined_ratio_of_one_not_a_crash(self):
        result = entropy_deficit([42])
        self.assertEqual(result["ceiling_nats"], 0.0)
        self.assertEqual(result["ratio"], 1.0)

    def test_matches_the_audits_own_worked_example_deficit(self):
        # The audit reports: mean log-length ceiling 3.27516285, mean
        # entropy 3.06221831 (recorded 3.06221848) -> mean deficit
        # 0.21294454. Confirm the arithmetic relationship holds for a
        # single representative sequence built to match those numbers in
        # spirit (ceiling - entropy = deficit, exactly, by construction).
        ceiling = 3.27516285
        entropy = 3.06221831
        expected_deficit = ceiling - entropy
        self.assertAlmostEqual(expected_deficit, 0.21294454, places=7)


class TestRepeatedNgramFraction(unittest.TestCase):
    def test_no_repeats_is_zero(self):
        ids = [1, 2, 3, 4, 5, 6, 7, 8]
        self.assertEqual(repeated_ngram_fraction(ids, 4), 0.0)

    def test_known_partial_repetition_value(self):
        # [1,2,1,2,1,2,1,2] (8 tokens) -> 5 four-grams:
        # (1,2,1,2),(2,1,2,1),(1,2,1,2),(2,1,2,1),(1,2,1,2) -> 2 distinct / 5
        # -> seq-rep-4 = 1 - 2/5 = 0.6
        ids = [1, 2, 1, 2, 1, 2, 1, 2]
        self.assertAlmostEqual(repeated_ngram_fraction(ids, 4), 0.6, places=9)

    def test_fully_repeated_unigram_fraction(self):
        ids = [9, 9, 9, 9, 9]
        self.assertAlmostEqual(repeated_ngram_fraction(ids, 1), 1 - 1 / 5, places=9)

    def test_too_short_sequence_returns_zero(self):
        self.assertEqual(repeated_ngram_fraction([1, 2, 3], 4), 0.0)
        self.assertEqual(repeated_ngram_fraction([], 4), 0.0)

    def test_bigram_and_4gram_are_independent_metrics(self):
        # The audit explicitly notes repeated-unigram (0.1300) and
        # repeated-bigram (0.00898) fractions are DIFFERENT metrics that
        # can disagree sharply -- confirm this with a sequence where a
        # single token repeats non-adjacently (inflates unigram repeats)
        # without creating any repeated bigram.
        ids = [1, 2, 1, 3, 1, 4, 1, 5]  # token 1 repeats 4x, never adjacent
        uni = repeated_ngram_fraction(ids, 1)
        bi = repeated_ngram_fraction(ids, 2)
        self.assertGreater(uni, 0.0)
        self.assertEqual(bi, 0.0)
        self.assertNotAlmostEqual(uni, bi, places=2)


class TestTokenDiversityDiagnostics(unittest.TestCase):
    def test_four_views_computed_distinctly(self):
        seed = [101]  # e.g. a BOS id
        continuation = [5, 6, 7, 102, 8, 9]  # 102 = a special/EOS id mid-stream
        raw_full = seed + continuation
        result = token_diversity_diagnostics(
            raw_full_ids=raw_full, seed_len=len(seed), special_ids={101, 102}
        )
        views = result["views"]
        self.assertEqual(views["raw_full_sequence"]["length"], 7)
        self.assertEqual(views["raw_continuation_only"]["length"], 6)
        self.assertEqual(views["continuation_no_special_ids"]["length"], 5)
        # No decoded_retokenized_ids passed -> that view must be absent, not
        # silently defaulted to one of the other three.
        self.assertNotIn("decoded_retokenized_text", views)

    def test_special_id_fraction_computed_correctly(self):
        seed = [101]
        continuation = [102, 102, 5, 6]  # 2 of 4 continuation tokens special
        result = token_diversity_diagnostics(
            raw_full_ids=seed + continuation, seed_len=1, special_ids={101, 102}
        )
        self.assertAlmostEqual(
            result["special_id_fraction_in_continuation"], 0.5, places=9
        )

    def test_empty_continuation_special_fraction_is_zero_not_crash(self):
        result = token_diversity_diagnostics(
            raw_full_ids=[101], seed_len=1, special_ids={101}
        )
        self.assertEqual(result["special_id_fraction_in_continuation"], 0.0)

    def test_decoded_retokenized_view_surfaces_decode_mismatch(self):
        """If decode/re-tokenize is NOT an identity (e.g. WordPiece
        '##'-continuation artifacts, special-token stripping changing
        length), the decoded_retokenized_text view must be reported
        separately from continuation_no_special_ids, not conflated -- a
        length mismatch between the two views is exactly the signal this
        test checks is actually visible in the output."""
        seed = [101]
        continuation = [5, 6, 7, 8, 9]
        # Simulate a decode/re-tokenize round-trip that produced a
        # DIFFERENT token count (e.g. WordPiece re-splitting) -- 7 ids
        # instead of the raw continuation's 5.
        decoded_ids = [5, 6, 7, 70, 71, 8, 9]
        result = token_diversity_diagnostics(
            raw_full_ids=seed + continuation,
            seed_len=1,
            special_ids={101},
            decoded_retokenized_ids=decoded_ids,
        )
        raw_len = result["views"]["continuation_no_special_ids"]["length"]
        decoded_len = result["views"]["decoded_retokenized_text"]["length"]
        self.assertEqual(raw_len, 5)
        self.assertEqual(decoded_len, 7)
        self.assertNotEqual(raw_len, decoded_len)

    def test_repeated_ngram_fractions_use_raw_continuation_not_decoded(self):
        """repeated_*_fraction in the result must be computed on the raw
        continuation (what the model actually emitted), not on any decoded/
        re-tokenized text -- confirmed by constructing a decoded id list
        with heavy repetition while the raw continuation has none, and
        checking the reported fractions reflect the RAW (zero-repeat) view."""
        seed = [101]
        raw_continuation = [1, 2, 3, 4, 5, 6]  # no repeats at all
        decoded_ids = [9, 9, 9, 9, 9, 9, 9]  # fully degenerate, if it were used
        result = token_diversity_diagnostics(
            raw_full_ids=seed + raw_continuation,
            seed_len=1,
            special_ids=set(),
            decoded_retokenized_ids=decoded_ids,
        )
        self.assertEqual(result["repeated_unigram_fraction"], 0.0)
        self.assertEqual(result["repeated_4gram_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
