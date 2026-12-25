"""P14d section 3/4: mask-feasibility and normalization-preservation checks
for H=85 (and other out-of-{32,64} budgets), using the tiny CPU SetFlow
fixture -- no real checkpoint needed to prove the mechanism itself is sound."""
import math

import torch

from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_rollout import (
    ADAPTIVE_CANVAS_LENGTH_DEFAULT,
    ADAPTIVE_H_NORM_DEFAULT,
    run_local_adaptive_episode,
)
from tests._tiny_setflow import make_tiny_setflow


def _make_policy(token_embed_dim):
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=12, hidden_dim=16,
        num_layers=1, num_heads=2, dropout=0.0, use_budget_prior=True, residual_blocks=1,
    )
    policy.eval()
    return policy


def test_h85_runs_on_a_canvas_too_small_for_h_without_crashing():
    # length=8 canvas (7 candidate positions) with H=85 requested: effective_H
    # must clamp to length-1, not crash or silently misbehave.
    model = make_tiny_setflow(seed=3, length=8, vocab_size=24)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    policy = _make_policy(token_embed_dim)

    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        return policy.sample_adaptive_action(
            scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions,
        )

    trace = run_local_adaptive_episode(
        model, H=85, W=4, action_fn=action_fn, num_flow_steps=model.num_flow_steps,
        time_schedule="uniform_physical", device="cpu", generator_seed=1, mask_seed=2,
        decode_fn=lambda ids: None,
    )
    assert trace.effective_H == 7  # length - 1
    assert trace.requested_H == 85
    all_committed = [p for r in trace.rounds for p in r.committed_positions]
    assert len(all_committed) == len(set(all_committed)) == 7


def test_default_normalization_matches_p14c_training_constants():
    # The checkpoint's own feature_schema stores these two values verbatim
    # (see scripts/rl/train_grpo_setflow_budget.py::_save_adaptive_checkpoint)
    # -- this test pins the module-level defaults so a future edit can't
    # silently drift them without a visible test failure.
    assert ADAPTIVE_CANVAS_LENGTH_DEFAULT == 127
    assert ADAPTIVE_H_NORM_DEFAULT == 64.0


def test_h85_does_not_silently_override_h_norm():
    # H=85 > ADAPTIVE_H_NORM_DEFAULT(64): H_frac = H/h_norm > 1, an explicit
    # extrapolation signal the policy was never trained to see as anything
    # but "larger than any training H" -- never silently rescaled to [0, 1].
    model = make_tiny_setflow(seed=3, length=128, vocab_size=30522)
    from src.rl.setflow_rollout import _extract_adaptive_observation

    q = torch.softmax(torch.randn(1, 4, 30522), dim=-1)
    E = [10, 11, 12, 13]
    scalars, _, _ = _extract_adaptive_observation(
        q, E, f=10, A=100, n=4, b=85, H=85, r=0, W=32,
        length_norm=ADAPTIVE_CANVAS_LENGTH_DEFAULT, h_norm=ADAPTIVE_H_NORM_DEFAULT,
    )
    H_frac = scalars[:, 9]  # "budget_fraction" = H/h_norm, per ADAPTIVE_SCALAR_FEATURE_NAMES order
    assert torch.allclose(H_frac, torch.full_like(H_frac, 85 / 64.0))
    assert (H_frac > 1.0).all()


def test_overriding_h_norm_is_still_supported_for_a_future_fresh_model():
    # Spec: "A new normalization such as 127 belongs to a future fresh
    # model" -- the override path must still work, just never be invoked
    # implicitly for an existing P14c checkpoint.
    model = make_tiny_setflow(seed=3, length=16, vocab_size=24)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    policy = _make_policy(token_embed_dim)

    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        return policy.sample_adaptive_action(
            scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions,
        )

    trace = run_local_adaptive_episode(
        model, H=10, W=4, action_fn=action_fn, num_flow_steps=model.num_flow_steps,
        time_schedule="uniform_physical", device="cpu", generator_seed=1, mask_seed=2,
        decode_fn=lambda ids: None, length_norm=127.0, h_norm=127.0,
    )
    assert trace.actual_rounds > 0  # ran to completion under the overridden norms without error
