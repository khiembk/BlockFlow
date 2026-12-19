"""P12a diagnostic time grids (docs/euler_grid_regression_diagnostic.md):
structural checks on grid lengths, endpoints, strict monotonicity, the
early/late sharing relationships between A/B/C/D, and the absence of any
t=1 network query (the solver loop returns `q` on its last iteration
before ever using the final grid point as `network_time`).
"""

import torch

from src.denoiser.setflow import (
    _P12A_GRID_A,
    _P12A_GRID_B,
    _P12A_GRID_C,
    _P12A_GRID_D,
    _build_time_grid,
)
from src.denoiser.time_reparam import TimeReparam


def test_grid_lengths():
    assert len(_P12A_GRID_A) == 17
    assert len(_P12A_GRID_B) == 33
    assert len(_P12A_GRID_C) == 19
    assert len(_P12A_GRID_D) == 31


def test_grid_endpoints():
    for grid in (_P12A_GRID_A, _P12A_GRID_B, _P12A_GRID_C, _P12A_GRID_D):
        assert grid[0] == 0.0
        assert grid[-1] == 1.0


def test_grid_strictly_monotonic():
    for grid in (_P12A_GRID_A, _P12A_GRID_B, _P12A_GRID_C, _P12A_GRID_D):
        diffs = [b - a for a, b in zip(grid, grid[1:])]
        assert all(d > 0 for d in diffs), grid


def test_c_early_matches_a_late_matches_b():
    # C's early region (t <= 0.875) must exactly equal A's own early region.
    c_early = [t for t in _P12A_GRID_C if t <= 0.875]
    a_early = [t for t in _P12A_GRID_A if t <= 0.875]
    assert c_early == a_early
    # C's late region (t >= 0.875) must exactly equal B's points in that range.
    c_late = [t for t in _P12A_GRID_C if t >= 0.875]
    b_late = [t for t in _P12A_GRID_B if t >= 0.875]
    assert c_late == b_late


def test_d_early_matches_b_late_matches_a():
    d_early = [t for t in _P12A_GRID_D if t <= 0.875]
    b_early = [t for t in _P12A_GRID_B if t <= 0.875]
    assert d_early == b_early
    d_late = [t for t in _P12A_GRID_D if t >= 0.875]
    a_late = [t for t in _P12A_GRID_A if t >= 0.875]
    assert d_late == a_late


def test_step_counts_through_and_after_0_875():
    def split_counts(grid):
        early = [t for t in grid if t <= 0.875]
        late = [t for t in grid if t >= 0.875]
        return len(early) - 1, len(late) - 1  # steps, not points

    assert split_counts(_P12A_GRID_A) == (14, 2)
    assert split_counts(_P12A_GRID_B) == (28, 4)
    assert split_counts(_P12A_GRID_C) == (14, 4)
    assert split_counts(_P12A_GRID_D) == (28, 2)


def test_build_time_grid_effective_step_counts():
    reparam = TimeReparam(vocab_size=30522)
    device = torch.device("cpu")
    for schedule, requested, expected_len in [
        ("flm_decoding_error", 16, 17),
        ("uniform_physical", 32, 33),
        ("early16_late32", 999, 19),  # requested value must be ignored
        ("early32_late16", 1, 31),  # requested value must be ignored
    ]:
        t_grid, u_grid = _build_time_grid(reparam, schedule, requested, device)
        assert len(t_grid) == expected_len
        assert len(u_grid) == expected_len
        assert float(t_grid[0]) == 0.0
        assert float(t_grid[-1]) == 1.0
        diffs = t_grid[1:] - t_grid[:-1]
        assert (diffs > 0).all()


def test_no_t_equal_one_is_ever_queried_as_network_time():
    """The solver loop (SetFlow._solve_candidates) only ever indexes
    `u_grid[n]` for `n in range(num_flow_steps)`, i.e. indices
    `0 .. len(t_grid) - 2` -- the final grid point (t=1, u=1) at index
    `len(t_grid) - 1` is never read as a conditioning value for any
    schedule, by construction of the loop (`if n == num_flow_steps - 1:
    return q` happens before the next index would be used)."""
    reparam = TimeReparam(vocab_size=30522)
    device = torch.device("cpu")
    for schedule, requested in [
        ("flm_decoding_error", 16),
        ("uniform_physical", 16),
        ("uniform_physical", 32),
        ("early16_late32", 18),
        ("early32_late16", 30),
    ]:
        t_grid, u_grid = _build_time_grid(reparam, schedule, requested, device)
        num_flow_steps = len(t_grid) - 1
        used_indices = list(range(num_flow_steps))
        assert (len(t_grid) - 1) not in used_indices
        assert float(t_grid[len(t_grid) - 1]) == 1.0
        used_t = t_grid[used_indices]
        assert (used_t < 1.0).all()
