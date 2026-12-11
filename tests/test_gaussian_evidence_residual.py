"""Unit tests for `apply_gaussian_evidence_residual` (P2 of the Gaussian
evidence task, see docs/blockflow_gaussian_evidence_audit.md /
docs/blockflow_gaussian_evidence_results.md). Pure-tensor tests, no model/
checkpoint -- the analytic formula itself is already verified in
`tests/test_gaussian_evidence_channel.py`; this file verifies the production
helper's *plumbing* (no-op-when-disabled, shape handling, masking, numerical
stability near t=1, and the cap).
"""

import torch

from src.denoiser.blockflow import apply_gaussian_evidence_residual


def test_disabled_is_a_true_noop_returns_same_object():
    """`enabled=False` must return `logits` itself, not a recomputed-but-equal
    tensor -- proves the default configuration does zero extra work and is
    bitwise identical to code that never heard of this helper."""
    logits = torch.randn(2, 3, 5)
    z = torch.randn(2, 3, 5)
    t = torch.rand(2)
    active_mask = torch.ones(2, 3, dtype=torch.bool)
    out = apply_gaussian_evidence_residual(
        logits,
        z,
        t,
        active_mask,
        enabled=False,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    assert out is logits


def test_enabled_matches_toy_bayes_posterior_with_nonuniform_prior():
    """With `logits = log(prior)` and `continuous_states = z`, the helper's
    output softmax must equal the exact Bayes posterior
    softmax(beta(t)*z + log(prior)) -- the same claim
    `test_nonuniform_prior_posterior_matches_bayes_rule` verifies by hand in
    tests/test_gaussian_evidence_channel.py, now checked through the actual
    production helper instead of a reimplementation."""
    rng = torch.Generator().manual_seed(2)
    vocab_size = 6
    prior = torch.distributions.Dirichlet(torch.full((vocab_size,), 2.0)).sample()
    for t_val in (0.2, 0.5, 0.8):
        z = torch.randn(vocab_size, generator=rng)
        logits = torch.log(prior)[None, None, :]
        continuous_states = z[None, None, :]
        t = torch.tensor([t_val])
        active_mask = torch.ones(1, 1, dtype=torch.bool)

        out = apply_gaussian_evidence_residual(
            logits,
            continuous_states,
            t,
            active_mask,
            enabled=True,
            evidence_scale=1.0,
            evidence_max_coeff=1e6,
        )
        got_posterior = out[0, 0].softmax(dim=-1)

        beta = t_val / (1 - t_val) ** 2
        expected_logits = beta * z + torch.log(prior)
        expected_posterior = expected_logits.softmax(dim=-1)

        assert torch.allclose(got_posterior, expected_posterior, atol=1e-6)


def test_shapes_B_scalar_and_B_L_per_position_with_padding():
    """`t` may be `(B,)` or `(B, L)`; both must produce finite `(B, L, V)`
    output, with a mix of active/clean/padding positions in the mask."""
    batch_size, length, vocab_size = 2, 5, 4
    logits = torch.randn(batch_size, length, vocab_size)
    z = torch.randn(batch_size, length, vocab_size)
    active_mask = torch.tensor(
        [[True, True, False, False, False], [False, True, True, True, False]]
    )

    t_scalar = torch.rand(batch_size)
    out_scalar = apply_gaussian_evidence_residual(
        logits,
        z,
        t_scalar,
        active_mask,
        enabled=True,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    assert out_scalar.shape == (batch_size, length, vocab_size)
    assert torch.isfinite(out_scalar).all()

    t_per_position = torch.rand(batch_size, length)
    out_per_position = apply_gaussian_evidence_residual(
        logits,
        z,
        t_per_position,
        active_mask,
        enabled=True,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    assert out_per_position.shape == (batch_size, length, vocab_size)
    assert torch.isfinite(out_per_position).all()


def test_stable_at_t_near_one_no_nan_inf():
    """beta(t) = t/(1-t)^2 is unbounded as t -> 1 (locked in by
    test_beta_requires_stable_clip_near_t_equals_1 in
    test_gaussian_evidence_channel.py). The helper must still return finite
    values at t=0.999, t=0.9999, and literal t=1.0."""
    vocab_size = 4
    logits = torch.randn(3, 1, vocab_size)
    z = torch.randn(3, 1, vocab_size)
    active_mask = torch.ones(3, 1, dtype=torch.bool)
    t = torch.tensor([0.999, 0.9999, 1.0])

    out = apply_gaussian_evidence_residual(
        logits,
        z,
        t,
        active_mask,
        enabled=True,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    assert torch.isfinite(out).all()


def test_cap_binds_near_t_equals_one():
    """When the uncapped beta(t) would exceed `evidence_max_coeff`, the
    applied coefficient must equal the cap exactly, not the uncapped value --
    this is the thing `evidence_max_coeff` exists to guarantee."""
    vocab_size = 4
    z = torch.ones(1, 1, vocab_size)  # nonzero so the residual is observable
    logits = torch.zeros(1, 1, vocab_size)
    active_mask = torch.ones(1, 1, dtype=torch.bool)
    t = torch.tensor([0.9999])
    uncapped_beta = (t / (1 - t) ** 2).item()
    cap = 2.0
    assert uncapped_beta > cap * 100  # sanity: genuinely would blow past the cap

    out = apply_gaussian_evidence_residual(
        logits,
        z,
        t,
        active_mask,
        enabled=True,
        evidence_scale=1.0,
        evidence_max_coeff=cap,
    )
    applied_coeff = (out[0, 0, 0] - logits[0, 0, 0]).item()
    assert abs(applied_coeff - cap) < 1e-4


def test_inactive_positions_never_modified_even_when_enabled():
    """Positions where `active_mask` is False must come back byte-for-byte
    identical to the input logits, regardless of how extreme `t` is there --
    the residual must never leak onto clean/committed positions."""
    vocab_size = 4
    logits = torch.randn(1, 3, vocab_size)
    z = torch.randn(1, 3, vocab_size)
    active_mask = torch.tensor([[True, False, True]])
    t = torch.tensor([[0.5, 1.0, 0.5]])

    out = apply_gaussian_evidence_residual(
        logits,
        z,
        t,
        active_mask,
        enabled=True,
        evidence_scale=1.0,
        evidence_max_coeff=50.0,
    )
    assert torch.equal(out[:, 1, :], logits[:, 1, :])


def test_scale_zero_with_flag_on_is_distinct_codepath_but_numerically_equivalent():
    """`evidence_scale=0.0` with the flag ON must be a genuinely distinct,
    testable configuration from the flag OFF, per the task brief -- not the
    same early-return. It runs the full computation (returns a new tensor,
    not the same object) but lands on the same numeric values as flag-off
    since the residual itself is exactly zero."""
    logits = torch.randn(1, 2, 4)
    z = torch.randn(1, 2, 4)
    t = torch.rand(1)
    active_mask = torch.ones(1, 2, dtype=torch.bool)

    out_off = apply_gaussian_evidence_residual(
        logits,
        z,
        t,
        active_mask,
        enabled=False,
        evidence_scale=0.0,
        evidence_max_coeff=50.0,
    )
    out_on_scale_zero = apply_gaussian_evidence_residual(
        logits,
        z,
        t,
        active_mask,
        enabled=True,
        evidence_scale=0.0,
        evidence_max_coeff=50.0,
    )
    assert out_off is logits
    assert out_on_scale_zero is not logits
    assert torch.allclose(out_on_scale_zero, logits)
