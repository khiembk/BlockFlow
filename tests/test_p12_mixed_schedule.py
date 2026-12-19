"""P12 mixed_physical_flm schedule (docs/p12_mixed_schedule_results.md):
validates TimeReparam.build_mixed_grid and SetFlow._build_time_grid's
"mixed_physical_flm" branch BEFORE running any generation -- exact parity
at alpha=0/1 with the existing uniform_physical/flm_decoding_error
branches, endpoints, strict monotonicity for intermediate alpha, and that
network conditioning (`u_grid`) is always the ORIGINAL `t_to_tau(t_grid)`,
never `tau_alpha(t_grid)` or `n/N`.
"""

import numpy as np
import pytest
import torch

from src.denoiser.setflow import _build_time_grid
from src.denoiser.time_reparam import TimeReparam


@pytest.fixture(scope="module")
def reparam():
    return TimeReparam(vocab_size=30522)


def test_mix_alpha_zero_matches_uniform_physical_exactly(reparam):
    device = torch.device("cpu")
    for n in (8, 12, 16):
        t_mixed, u_mixed = _build_time_grid(
            reparam, "mixed_physical_flm", n, device, mix_alpha=0.0
        )
        t_uniform, u_uniform = _build_time_grid(reparam, "uniform_physical", n, device)
        assert torch.equal(t_mixed, t_uniform)
        assert torch.equal(u_mixed, u_uniform)


def test_mix_alpha_one_matches_flm_decoding_error_exactly(reparam):
    device = torch.device("cpu")
    for n in (8, 12, 16):
        t_mixed, u_mixed = _build_time_grid(
            reparam, "mixed_physical_flm", n, device, mix_alpha=1.0
        )
        t_flm, u_flm = _build_time_grid(reparam, "flm_decoding_error", n, device)
        assert torch.equal(t_mixed, t_flm)
        assert torch.equal(u_mixed, u_flm)


def test_intermediate_alpha_endpoints_and_monotonic(reparam):
    device = torch.device("cpu")
    for alpha in (0.25, 0.5, 0.75):
        t_grid, u_grid = _build_time_grid(
            reparam, "mixed_physical_flm", 16, device, mix_alpha=alpha
        )
        assert len(t_grid) == 17
        assert float(t_grid[0]) == 0.0
        assert float(t_grid[-1]) == 1.0
        diffs = t_grid[1:] - t_grid[:-1]
        assert (diffs > 0).all(), (alpha, t_grid.tolist())
        assert torch.isfinite(t_grid).all()
        assert torch.isfinite(u_grid).all()


def test_conditioning_is_always_original_tau_not_mixed_or_linear(reparam):
    """The network must see t_to_tau(t_n), never tau_alpha(t_n) or n/N."""
    device = torch.device("cpu")
    num_flow_steps = 16
    for alpha in (0.25, 0.5, 0.75):
        t_grid, u_grid = _build_time_grid(
            reparam, "mixed_physical_flm", num_flow_steps, device, mix_alpha=alpha
        )
        expected_u = reparam.t_to_tau(t_grid)
        assert torch.allclose(u_grid, expected_u)

        # u_grid must NOT equal n/N (that would mean conditioning on the
        # mixed-space coordinate instead of the true tau).
        linear_targets = torch.linspace(0, 1, num_flow_steps + 1)
        assert not torch.allclose(u_grid, linear_targets, atol=1e-3)

        # u_grid must NOT equal tau_alpha(t_grid) itself (the mixed map),
        # except trivially where alpha(t) happens to coincide with t.
        alpha_dense_t = torch.from_numpy(
            np.interp(t_grid.numpy(), reparam._t_grid_dense, reparam._alpha_grid_dense)
        ).float()
        tau_alpha_grid = (1 - alpha) * t_grid + alpha * alpha_dense_t
        assert not torch.allclose(u_grid, tau_alpha_grid, atol=1e-3)


def test_build_mixed_grid_rejects_out_of_range_alpha(reparam):
    with pytest.raises(ValueError):
        reparam.build_mixed_grid(-0.01, 16)
    with pytest.raises(ValueError):
        reparam.build_mixed_grid(1.01, 16)


def test_build_time_grid_rejects_out_of_range_alpha_for_mixed_schedule(reparam):
    device = torch.device("cpu")
    with pytest.raises(ValueError):
        _build_time_grid(reparam, "mixed_physical_flm", 16, device, mix_alpha=-0.5)
    with pytest.raises(ValueError):
        _build_time_grid(reparam, "mixed_physical_flm", 16, device, mix_alpha=1.5)


def test_mixed_schedule_requires_mix_alpha(reparam):
    device = torch.device("cpu")
    with pytest.raises(ValueError):
        _build_time_grid(reparam, "mixed_physical_flm", 16, device, mix_alpha=None)


def test_build_mixed_grid_is_cached(reparam):
    g1 = reparam.build_mixed_grid(0.5, 16)
    g2 = reparam.build_mixed_grid(0.5, 16)
    assert g1 is g2  # identical cached tensor object, not just equal values


def test_different_num_flow_steps_give_different_shapes(reparam):
    for n in (8, 12, 16):
        t_grid = reparam.build_mixed_grid(0.5, n)
        assert len(t_grid) == n + 1
