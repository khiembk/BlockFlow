"""Correctness checks for `TimeReparam.tau_to_t` (vocab-size-aware time
reparameterization, see src/denoiser/time_reparam.py and
docs/blockflow_old_code_root_cause_audit.md, finding #7): monotonicity,
finiteness across the full [0,1] range, and the structural claim that the
Euler solver's `(p_theta - z) / (1 - t)` division never sees `t == 1`.
"""

import numpy as np
import torch

from src.denoiser.time_reparam import TimeReparam, compute_alpha_exact


def test_tau_to_t_finite_and_in_unit_interval():
    for vocab_size in (4, 20, 1000, 32128):
        reparam = TimeReparam(vocab_size=vocab_size)
        tau = torch.linspace(0.0, 1.0, 257)
        t = reparam.tau_to_t(tau)
        assert torch.isfinite(t).all(), vocab_size
        assert (t >= 0.0).all() and (t <= 1.0).all(), vocab_size


def test_tau_to_t_monotonic_nondecreasing():
    """Uniform-in-difficulty sampling requires the tau->t map to be
    (non-strictly) monotonic -- a larger tau must never map to a smaller t."""
    for vocab_size in (4, 20, 1000):
        reparam = TimeReparam(vocab_size=vocab_size)
        tau = torch.linspace(0.0, 1.0, 513)
        t = reparam.tau_to_t(tau)
        diffs = t[1:] - t[:-1]
        assert (diffs >= -1e-6).all(), (vocab_size, diffs.min().item())


def test_tau_to_t_boundary_conditions():
    """tau=0 (hardest difficulty, alpha=0) maps to t near 0; tau=1 (trivial,
    alpha=1) maps to t near 1 -- compute_alpha_exact is constructed so alpha
    spans exactly [0,1] as t spans [0,1]."""
    for vocab_size in (4, 20, 1000):
        reparam = TimeReparam(vocab_size=vocab_size)
        t0 = reparam.tau_to_t(torch.tensor([0.0])).item()
        t1 = reparam.tau_to_t(torch.tensor([1.0])).item()
        assert t0 < 0.05, (vocab_size, t0)
        assert t1 > 0.95, (vocab_size, t1)


def test_tau_to_t_preserves_dtype_and_device():
    reparam = TimeReparam(vocab_size=20)
    tau = torch.linspace(0.0, 1.0, 9, dtype=torch.float64)
    t = reparam.tau_to_t(tau)
    assert t.dtype == torch.float64
    assert t.device == tau.device


def test_euler_schedule_never_reaches_t_equals_one_before_last_step():
    """`_solve_flow_round`'s Euler loop only ever divides by `(1 - t_cur)` for
    `t_cur = timesteps[step]`, `step in range(num_flow_steps)` -- i.e. up to
    `timesteps[num_flow_steps - 1]`, never `timesteps[num_flow_steps] == 1.0`
    itself. Confirms the zero-denominator case is avoided structurally by the
    loop bound, not by an epsilon-clamp, for the actual reparameterized
    schedule used at generation time."""
    for vocab_size in (20, 1000):
        reparam = TimeReparam(vocab_size=vocab_size)
        for num_flow_steps in (2, 8, 32):
            tau_steps = torch.linspace(0.0, 1.0, num_flow_steps + 1)
            timesteps = reparam.tau_to_t(tau_steps)
            last_used_t = timesteps[num_flow_steps - 1]
            assert last_used_t < 1.0, (vocab_size, num_flow_steps, last_used_t.item())
            denom = 1.0 - last_used_t
            assert torch.isfinite(denom) and denom > 0.0


def test_compute_alpha_exact_matches_monte_carlo():
    """Sanity-checks the closed-form Gauss-Hermite quadrature inside
    `compute_alpha_exact` against a direct Monte-Carlo estimate of
    q = P(argmax(z_t) == true token) for z_t = (1-t)*N(0,I_V) + t*one_hot(true).
    `compute_alpha_exact` returns `alpha = V/(V-1) * (q - 1/V)` (a baseline-
    corrected rescaling of q spanning exactly [0,1], not q itself -- the
    rescaling is inverted below before comparing)."""
    vocab_size = 50
    rng = np.random.default_rng(0)
    for t in (0.3, 0.6, 0.9):
        n_samples = 200_000
        noise = rng.normal(size=(n_samples, vocab_size))
        z = (1 - t) * noise
        z[:, 0] += t  # true token is index 0
        empirical_q = float((z.argmax(axis=-1) == 0).mean())
        exact_alpha = float(compute_alpha_exact(np.array([t]), vocab_size)[0])
        exact_q = exact_alpha * (vocab_size - 1) / vocab_size + 1 / vocab_size
        assert abs(empirical_q - exact_q) < 0.01, (t, empirical_q, exact_q)
