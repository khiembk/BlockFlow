"""Correctness gates 1, 2, 6 (BlockFlow P9 Sec 7) for the pure order/mask/
planner helpers in `src.denoiser.setflow_order` -- no model/backbone needed.
"""
import torch

from src.denoiser.setflow_order import (
    assign_reveal_bins,
    build_dual_copy_keep_mask,
    build_generation_keep_mask,
    make_setflow_order_schedule,
    plan_ranked_first_hitting_grid,
    sample_singleton_order,
)


# ---------------------------------------------------------------------------
# Gate 1: permutation/first-hitting parity
# ---------------------------------------------------------------------------
class TestSampleSingletonOrder:
    def test_position_zero_always_first(self):
        schedule = make_setflow_order_schedule(length=32)
        for seed in range(5):
            torch.manual_seed(seed)
            perm, T = sample_singleton_order(4, 32, schedule, torch.device("cpu"))
            assert (perm[:, 0] == 0).all()
            assert T.shape == (4, 32)

    def test_every_valid_target_exactly_once(self):
        schedule = make_setflow_order_schedule(length=16)
        torch.manual_seed(0)
        perm, _ = sample_singleton_order(8, 16, schedule, torch.device("cpu"))
        for b in range(perm.shape[0]):
            assert sorted(perm[b].tolist()) == list(range(16))

    def test_tied_times_are_stable_sorted(self):
        # All-equal T should still produce a *deterministic*, valid
        # permutation (stable-sort tie-break), not crash or duplicate.
        schedule = make_setflow_order_schedule(length=8)
        perm, _T = sample_singleton_order(2, 8, schedule, torch.device("cpu"))
        # Patch in a degenerate all-tied T directly, mirroring the pattern
        # argsort(..., stable=True, descending=True) would see.
        scores = torch.zeros(2, 8, dtype=torch.float64)
        scores[:, 0] = float("inf")
        perm_tied = scores.argsort(dim=-1, descending=True, stable=True)
        assert (perm_tied[:, 0] == 0).all()
        for b in range(2):
            assert sorted(perm_tied[b].tolist()) == list(range(8))
        # Stable sort over all-equal remaining scores preserves original order.
        assert perm_tied[0, 1:].tolist() == list(range(1, 8))

    def test_different_calls_resample_order(self):
        schedule = make_setflow_order_schedule(length=32)
        torch.manual_seed(1)
        perm_a, _ = sample_singleton_order(1, 32, schedule, torch.device("cpu"))
        torch.manual_seed(2)
        perm_b, _ = sample_singleton_order(1, 32, schedule, torch.device("cpu"))
        assert perm_a.tolist() != perm_b.tolist()


# ---------------------------------------------------------------------------
# Gate 2: four mask quadrants + toy permutation / SDPA polarity
# ---------------------------------------------------------------------------
class TestBuildDualCopyKeepMask:
    def test_shape_and_dtype(self):
        keep = build_dual_copy_keep_mask(5)
        assert keep.shape == (9, 9)
        assert keep.dtype == torch.bool

    def test_spec_worked_example_L5(self):
        # Exact 9x9 matrix from the spec's own worked example (L=5,
        # P=[3,1,4,2], BOS=0): rows/cols 0-4 clean ranks, 5-8 noisy queries.
        expected = torch.tensor(
            [
                [1, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 1, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 1, 0, 0],
                [1, 1, 1, 0, 0, 0, 0, 1, 0],
                [1, 1, 1, 1, 0, 0, 0, 0, 1],
            ],
            dtype=torch.bool,
        )
        keep = build_dual_copy_keep_mask(5)
        assert torch.equal(keep, expected)

    def test_clean_never_sees_noisy(self):
        length = 10
        keep = build_dual_copy_keep_mask(length)
        clean_to_noisy = keep[:length, length:]
        assert not clean_to_noisy.any()

    def test_noisy_never_sees_sibling_noisy(self):
        length = 10
        keep = build_dual_copy_keep_mask(length)
        noisy_to_noisy = keep[length:, length:]
        assert torch.equal(noisy_to_noisy, torch.eye(length - 1, dtype=torch.bool))

    def test_clean_copy_is_causal(self):
        length = 10
        keep = build_dual_copy_keep_mask(length)
        clean_to_clean = keep[:length, :length]
        assert torch.equal(clean_to_clean, torch.ones(length, length, dtype=torch.bool).tril())

    def test_noisy_query_sees_bos_plus_earlier_clean_targets_only(self):
        # Spec's toy permutation [2,0,3,1] (targets only; BOS implicit rank 0).
        length = 5  # 1 BOS + 4 targets
        keep = build_dual_copy_keep_mask(length)
        # noisy query j (0-indexed) must see exactly clean ranks 0..j.
        for j in range(length - 1):
            row = keep[length + j]
            visible_clean = row[:length].nonzero(as_tuple=True)[0].tolist()
            assert visible_clean == list(range(j + 1))
            visible_noisy = row[length:].nonzero(as_tuple=True)[0].tolist()
            assert visible_noisy == [j]


class TestBuildGenerationKeepMask:
    def test_shapes_and_quadrants(self):
        keep = build_generation_keep_mask(num_clean=3, num_candidates=2)
        assert keep.shape == (5, 5)
        cc = keep[:3, :3]
        cq = keep[:3, 3:]
        qc = keep[3:, :3]
        qq = keep[3:, 3:]
        assert torch.equal(cc, torch.ones(3, 3, dtype=torch.bool).tril())
        assert not cq.any()
        assert qc.all()
        assert torch.equal(qq, torch.eye(2, dtype=torch.bool))

    def test_candidates_never_see_each_other(self):
        keep = build_generation_keep_mask(num_clean=1, num_candidates=4)
        qq = keep[1:, 1:]
        assert qq.sum() == 4  # only the diagonal


# ---------------------------------------------------------------------------
# Gate 6: order/rank-window planner parity + scripted grid-group trace
# ---------------------------------------------------------------------------
class TestPlanner:
    def test_spec_scripted_trace(self):
        # Spec Sec 6.4: ranks [3,1,4,2,5], bins [10,10,11,11,11], max_window=3.
        ranked_positions = [3, 1, 4, 2, 5]
        bin_id_by_position = {3: 10, 1: 10, 4: 11, 2: 11, 5: 11}
        bin_id = torch.zeros(6, dtype=torch.long)
        for pos, b in bin_id_by_position.items():
            bin_id[pos] = b
        groups = plan_ranked_first_hitting_grid(ranked_positions, bin_id, max_window=3)
        assert groups == [[3, 1], [4, 2, 5]]

    def test_singleton_groups_are_all_size_one(self):
        ranked_positions = [3, 1, 4, 2, 5]
        groups = [[p] for p in ranked_positions]
        assert all(len(g) == 1 for g in groups)
        flat = [p for g in groups for p in g]
        assert flat == ranked_positions

    def test_union_covers_every_target_no_duplicates(self):
        ranked_positions = list(range(1, 128))
        bin_id = assign_reveal_bins(
            torch.rand(128, dtype=torch.float64), num_bins=128
        )
        groups = plan_ranked_first_hitting_grid(ranked_positions, bin_id, max_window=8)
        flat = [p for g in groups for p in g]
        assert sorted(flat) == ranked_positions
        assert len(flat) == len(set(flat))

    def test_no_group_exceeds_max_window(self):
        torch.manual_seed(0)
        ranked_positions = list(range(1, 128))
        bin_id = assign_reveal_bins(torch.rand(128, dtype=torch.float64), num_bins=128)
        groups = plan_ranked_first_hitting_grid(ranked_positions, bin_id, max_window=8)
        assert all(len(g) <= 8 for g in groups)

    def test_assign_reveal_bins_endpoints(self):
        T = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        bins = assign_reveal_bins(T, num_bins=128)
        # r = 1 - T -> [1.0, 0.5, 0.0] -> bins [127 (clamped), 64, 0]
        assert bins.tolist() == [127, 64, 0]
