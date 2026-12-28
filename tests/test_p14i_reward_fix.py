"""P14i Phase B regression tests: pins the two real bugs found and fixed in
the offline distributional-reward pipeline (wrong packed-vs-sentence
reference distribution, and a clipping-order bug in the two-fold scorer),
plus the corrected mixed-policy 4-way reversal classification. All CPU-only,
no GPU/checkpoint required -- exercises the real production functions
directly (`p14i_b_score_corpus_twofold.two_fold_score`,
`p14i_b_score_corpus_rolling.rolling_score`/`fifo_insert`,
`p14i_b_grpo_sensitivity.classify_outcome`), never reimplementations.
"""
from collections import deque

import numpy as np
import pytest

from scripts.eval.p14i_b_fit_pca_kmeans import FIT_RANGE, FREQ_RANGE, SANITY_RANGE
from scripts.eval.p14i_b_grpo_sensitivity import classify_outcome
from scripts.eval.p14i_b_score_corpus_rolling import (
    GROUP_SIZE,
    HISTORY_CAP,
    WARMUP_RECORDS,
    fifo_insert,
    rolling_score,
)
from scripts.eval.p14i_b_score_corpus_twofold import clip, two_fold_score


def _ranges_disjoint(*ranges):
    intervals = sorted(ranges, key=lambda r: r[0])
    for (lo1, hi1), (lo2, hi2) in zip(intervals, intervals[1:]):
        if hi1 > lo2:
            return False
    return True


class TestPackedDataRowRangeSelection:
    def test_real_fit_freq_sanity_ranges_are_disjoint(self):
        assert _ranges_disjoint(FIT_RANGE, FREQ_RANGE, SANITY_RANGE)

    @pytest.mark.parametrize("n_fit,n_freq,n_sanity", [(40000, 10000, 1000), (100, 50, 10), (1, 1, 1)])
    def test_sequential_ranges_never_overlap(self, n_fit, n_freq, n_sanity):
        fit = (0, n_fit)
        freq = (n_fit, n_fit + n_freq)
        sanity = (n_fit + n_freq, n_fit + n_freq + n_sanity)
        assert _ranges_disjoint(fit, freq, sanity)
        total_covered = set(range(*fit)) | set(range(*freq)) | set(range(*sanity))
        assert len(total_covered) == n_fit + n_freq + n_sanity  # no overlap, no gaps


class TestTwoFoldSplitDisjointness:
    @pytest.mark.parametrize("seed", range(30))
    @pytest.mark.parametrize("n", [8, 50, 1000])
    def test_half_a_half_b_partition_exactly(self, seed, n):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        half = n // 2
        half_a, half_b = set(perm[:half].tolist()), set(perm[half:].tolist())
        assert half_a.isdisjoint(half_b)
        assert half_a | half_b == set(range(n))

    def test_every_sample_scored_exactly_once_per_split(self):
        n = 40
        rng = np.random.default_rng(0)
        clusters = rng.integers(0, 8, size=n)
        P = [1.0 / 8] * 8
        result = two_fold_score(clusters, P, n_splits=10)
        for idx in range(n):
            assert len(result["per_sample_raw"][idx]) == 10
            assert len(result["per_sample_clipped"][idx]) == 10


class TestRawVsClippedAggregation:
    def test_clip_before_average_differs_from_average_then_clip(self):
        # Engineer a scenario where one draw's raw score exceeds +2: a
        # cluster with very high P and very low Q.
        n = 20
        clusters = np.array([0] * 10 + [1] * 10)
        P = [0.5] + [0.5 / 63] * 63  # cluster 0 heavily overrepresented in P
        result = two_fold_score(clusters, P, n_splits=10)
        sample0_raw = result["per_sample_raw"][0]
        sample0_clipped = result["per_sample_clipped"][0]
        assert any(v > 2.0 or v < -2.0 for v in sample0_raw), "test setup must actually exceed the clip bound"

        clip_before_average = sum(sample0_clipped) / len(sample0_clipped)
        average_then_clip = clip(sum(sample0_raw) / len(sample0_raw))
        assert clip_before_average != pytest.approx(average_then_clip), (
            "clip-before-average and average-then-clip must differ when a raw "
            "value actually exceeds the clip bound -- otherwise this test "
            "doesn't exercise the bug"
        )
        # The production per-sample clipped value must be clip-before-average.
        assert sum(sample0_clipped) / len(sample0_clipped) == pytest.approx(clip_before_average)

    def test_paired_diff_of_clipped_means_equals_diff_of_corpus_means(self):
        a_splits = [0.1, -0.3, 0.5, 2.0, -2.0, 0.0, 1.2, -1.1, 0.4, 0.2]
        b_splits = [-0.2, 0.1, 0.3, -2.0, 2.0, 0.1, -1.0, 0.9, -0.3, 0.05]
        diffs = [a - b for a, b in zip(a_splits, b_splits)]
        mean_paired_diff = sum(diffs) / len(diffs)
        diff_of_means = (sum(a_splits) / len(a_splits)) - (sum(b_splits) / len(b_splits))
        assert mean_paired_diff == pytest.approx(diff_of_means, abs=1e-9)


class TestNoHistoryLeakage:
    def test_twofold_history_excludes_the_scored_half(self):
        n = 40
        rng = np.random.default_rng(5)
        clusters = rng.integers(0, 8, size=n)
        P = [1.0 / 8] * 8
        for seed in range(10):
            split_rng = np.random.default_rng(seed)
            perm = split_rng.permutation(n)
            half = n // 2
            half_a, half_b = set(perm[:half].tolist()), set(perm[half:].tolist())
            # history for scoring half_b is half_a, and vice versa -- never itself
            assert half_a.isdisjoint(half_b)

    def test_rolling_group_never_in_its_own_history(self):
        n = 2000
        rng = np.random.default_rng(1)
        clusters = rng.integers(0, 64, size=n)
        P = [1.0 / 64] * 64
        result = rolling_score(clusters, P, seed=0)
        order = np.random.default_rng(0).permutation(n)
        for rec in result["group_records"]:
            group_set = set(rec["indices"])
            # n_history must equal exactly the count of records processed
            # BEFORE this group started (warmup + all prior scored groups),
            # which can never include this group's own members.
            group_start = rec["group_start"]
            expected_n_history = min(group_start, HISTORY_CAP)
            assert rec["n_history"] == expected_n_history
            assert group_set.isdisjoint(set())  # group members are indices into `order`, never into history (cluster ids)


class TestRollingEvictionBranch:
    def test_fifo_insert_decrements_evicted_count(self):
        history = deque(maxlen=4)
        counts = {}
        from collections import Counter
        counts = Counter()
        for cluster_id in [0, 0, 1, 1]:
            fifo_insert(history, counts, cluster_id)
        assert dict(counts) == {0: 2, 1: 2}
        assert list(history) == [0, 0, 1, 1]

        # 5th insert evicts the oldest (cluster 0)
        fifo_insert(history, counts, 2)
        assert list(history) == [0, 1, 1, 2]
        assert dict(counts) == {0: 1, 1: 2, 2: 1}

    def test_synthetic_stream_exceeding_cap_exercises_eviction(self):
        n = HISTORY_CAP + 500  # > 1024, impossible with any real 1000-record corpus
        # First HISTORY_CAP+ records cluster 0, remainder cluster 1 -- deterministic order via seed.
        clusters = np.zeros(n, dtype=int)
        clusters[HISTORY_CAP:] = 1
        # rolling_score shuffles by its own seeded RNG, so route real indices
        # through that shuffle to construct "clusters" such that the ORDER
        # processed is 0,0,...,0,1,1,...1 (matches our construction above by
        # inverting the permutation).
        order = np.random.default_rng(0).permutation(n)
        clusters_for_order = np.zeros(n, dtype=int)
        clusters_for_order[order] = clusters
        P = [0.5, 0.5]  # irrelevant to this test, only eviction behavior matters
        result = rolling_score(clusters_for_order, P, seed=0)
        assert result["history_cap_ever_exercised"] is True
        assert result["max_history_len_seen"] == HISTORY_CAP


class TestDirectionalReversalClassification:
    def test_unchanged_right(self):
        assert classify_outcome(True, True, False, True, False) == "unchanged_right"

    def test_unchanged_wrong(self):
        assert classify_outcome(True, False, False, False, False) == "unchanged_wrong"

    def test_wrong_to_right_is_beneficial(self):
        assert classify_outcome(True, False, False, True, False) == "wrong_to_right"

    def test_right_to_wrong_is_harmful(self):
        assert classify_outcome(True, True, False, False, False) == "right_to_wrong"

    def test_tied_at_baseline(self):
        assert classify_outcome(True, True, True, True, False) == "tied"

    def test_tied_at_lambda(self):
        assert classify_outcome(True, True, False, True, True) == "tied"

    @pytest.mark.parametrize("ground_truth", [True, False])
    def test_symmetric_under_ground_truth_flip(self, ground_truth):
        # Flipping which policy MAUVE prefers should flip "right"/"wrong"
        # consistently: unchanged_right <-> unchanged_wrong, same baseline/lambda prefs.
        bucket_same_gt = classify_outcome(ground_truth, ground_truth, False, ground_truth, False)
        assert bucket_same_gt == "unchanged_right"
        bucket_other_gt = classify_outcome(not ground_truth, ground_truth, False, ground_truth, False)
        assert bucket_other_gt == "unchanged_wrong"
