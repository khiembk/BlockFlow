"""P14i Phase C regression tests: pins the frontier-hit metric fix and the
schedule-only native-planner reimplementation's correctness invariants. All
CPU-only, no checkpoint/GPU needed -- `make_setflow_order_schedule`/
`compute_first_hitting_times`/`plan_ranked_first_hitting_grid` need only the
P11 checkpoint's known scalar config (length=128, desired_window=4,
max_window=8, order_grid_steps=128 -- confirmed by reading the checkpoint's
own embedded config, documented here as matching it, not the live network).
"""
import random

import pytest
import torch

from scripts.eval.p14i_c_schedule_metrics import frontier_hit, full_window_commit_hit, offsets_from_frontier
from scripts.eval.p14i_schedule_simulator import _sample_mask_fast
from src.denoiser.setflow_order import make_setflow_order_schedule, plan_ranked_first_hitting_grid
from src.rl.adaptive_window import mandatory_prefix
from src.rl.budget_mask_policy import calibrate_intercept, clip_target_count

# P11 150M LM1B checkpoint's actual embedded config (confirmed by direct read).
LENGTH = 128
DESIRED_WINDOW = 4
MAX_WINDOW = 8
ORDER_GRID_STEPS = 128


class TestFrontierHitAndOffsets:
    @pytest.mark.parametrize("mask,expected_hit", [
        ([True, False, True], True),
        ([False, True, True], False),
        ([True, True, True], True),
    ])
    def test_sparse_E_examples(self, mask, expected_hit):
        E = [2, 5, 11]
        f = E[0]
        committed = [E[i] for i, m in enumerate(mask) if m]
        assert frontier_hit(f, committed) == expected_hit

    def test_native_group_example(self):
        group = [5, 2]
        f = 2
        assert frontier_hit(f, group) is True
        assert offsets_from_frontier(f, group) == [3, 0]

    def test_full_window_commit_hit_is_old_metric(self):
        assert full_window_commit_hit([True, True, True]) is True
        assert full_window_commit_hit([True, False, True]) is False

    def test_frontier_hit_and_full_window_can_disagree(self):
        # mask=[1,0,1] over E=[2,5,11]: frontier hit (position 2 committed)
        # but NOT a full-window commit (position 5 not committed) -- the
        # whole point of the two being distinct metrics.
        mask = [True, False, True]
        assert frontier_hit(2, [2, 11]) is True
        assert full_window_commit_hit(mask) is False


class TestScheduleOnlyCoverage:
    """`make_setflow_order_schedule`/`plan_ranked_first_hitting_grid` need
    only scalar config -- no model/backbone/checkpoint required."""

    def _draw_schedule(self, order_schedule, schedule_seed):
        torch.manual_seed(schedule_seed)
        T = order_schedule.compute_first_hitting_times(
            batch_size=1, length=LENGTH, device="cpu", dtype=torch.float64
        )[0]
        ranked = sorted(range(1, LENGTH), key=lambda i: (-float(T[i]), i))
        r = 1.0 - T
        bin_id = (ORDER_GRID_STEPS * r).floor().long().clamp(0, ORDER_GRID_STEPS - 1)
        return plan_ranked_first_hitting_grid(ranked, bin_id, MAX_WINDOW)

    @pytest.mark.parametrize("seed", range(10))
    def test_exact_coverage_no_bos_no_empty_groups(self, seed):
        order_schedule = make_setflow_order_schedule(
            length=LENGTH, desired_window=DESIRED_WINDOW, max_window=MAX_WINDOW,
        )
        groups = self._draw_schedule(order_schedule, seed)
        seen = set()
        for g in groups:
            assert len(g) > 0, "empty group"
            assert 0 not in g, "BOS scheduled"
            for p in g:
                assert p not in seen, f"position {p} committed twice"
                seen.add(p)
        assert seen == set(range(1, LENGTH))

    def test_within_group_order_preserved_not_resorted(self):
        # Direct reproduction of setflow_order.py's own documented example
        # (tests/test_setflow_order.py::TestPlanner::test_spec_scripted_trace).
        ranked_positions = [3, 1, 4, 2, 5]
        bin_id_by_position = {0: -1, 3: 10, 1: 10, 4: 11, 2: 11, 5: 11}  # 0 (BOS) unused, never in ranked_positions
        bin_id = [bin_id_by_position[p] for p in range(6)]  # indexable by position id
        groups = plan_ranked_first_hitting_grid(ranked_positions, bin_id, max_window=3)
        assert groups == [[3, 1], [4, 2, 5]]


class TestAdaptiveFeasibilityCompletion:
    """Every simulated position-bias schedule must complete within H=85
    rounds (adaptive feasibility, matching `mandatory_prefix`'s own
    invariant) -- fast regression version of the runtime assertion added to
    `p14i_schedule_simulator.py`."""

    @pytest.mark.parametrize("alpha", [0.0, 0.15, 0.30, 0.50])
    @pytest.mark.parametrize("seed", range(5))
    def test_schedule_completes_within_H(self, alpha, seed):
        W, H = 16, 85
        rng = random.Random(seed)
        U = set(range(1, 128))
        b = H
        n_rounds = 0
        while U:
            E, r = mandatory_prefix(U, W, b)
            n = len(E)
            A = len(U)
            if n <= 1 or r >= n:
                mask = [True] * n
            else:
                f = E[0]
                bias_vals = [-alpha * (p - f) for p in E]
                target = clip_target_count(A, b, r, n)
                c = calibrate_intercept(bias_vals, r, target, tol=1e-4, max_iter=30)
                mask = _sample_mask_fast(bias_vals, r, c, rng)
            committed = {E[i] for i in range(n) if mask[i]}
            U -= committed
            b = max(b - 1, 0)
            n_rounds += 1
            assert n_rounds <= H, f"schedule exceeded H={H} rounds (alpha={alpha}, seed={seed})"
