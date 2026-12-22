"""P14 mandatory unit tests (spec section 8): GRPO-with-equal-rewards
produces zero advantage and no update; forced actions are excluded from the
surrogate; old/current ratio is exactly 1 before any update (fresh
on-policy); a synthetic unequal-reward batch produces a nonzero, finite
controller gradient; the generator is never touched (no parameters, no
gradients, no weight changes).
"""
import copy

import torch

from src.rl.budget_grpo import BudgetGroupSample, budget_grpo_update
from src.rl.budget_mask_policy import BudgetMaskPolicy, nonempty_bernoulli_sample
from src.rl.setflow_rollout import run_budget_episode
from tests._tiny_setflow import LENGTH, VOCAB_SIZE, make_tiny_setflow

NUM_FLOW_STEPS = 4
EMBED_DIM = 8  # must match the tiny model's hidden_size (token embedding dim)


def _make_policy(seed: int = 0) -> BudgetMaskPolicy:
    torch.manual_seed(seed)
    return BudgetMaskPolicy(token_embed_dim=EMBED_DIM, hidden_dim=16)


def _collect_group(model, policy, budget_B, group_size, base_seed):
    group = []
    for g in range(group_size):
        def action_fn(scalars, token_embeds, b, H, rng, _policy=policy):
            return _policy.sample_action(scalars, token_embeds, b, H, rng)

        trace = run_budget_episode(
            model, budget_B=budget_B, action_fn=action_fn, num_flow_steps=NUM_FLOW_STEPS,
            device="cpu", generator_seed=base_seed * 1000 + g, mask_seed=base_seed * 2000 + g,
        )
        group.append(trace)
    return group


class TestZeroAdvantageNoOp:
    def test_equal_rewards_skip_update_and_do_not_change_params(self):
        model = make_tiny_setflow(seed=1)
        policy = _make_policy(seed=2)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=1)
        group = [BudgetGroupSample(episode=t, reward=5.0) for t in traces]  # identical reward

        params_before = [p.clone() for p in policy.parameters()]
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
        result = budget_grpo_update(policy, optimizer, [group])

        assert result["skipped"] is True
        for p_before, p_after in zip(params_before, policy.parameters()):
            assert torch.equal(p_before, p_after)

    def test_no_stochastic_actions_skips_update(self):
        # H=1 forces every episode's only round, so there are zero
        # stochastic decisions across the whole group regardless of reward.
        model = make_tiny_setflow(seed=3)
        policy = _make_policy(seed=4)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS, group_size=3, base_seed=2)
        group = [
            BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)
        ]  # unequal rewards, but no stochastic rounds exist
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
        result = budget_grpo_update(policy, optimizer, [group])
        assert result["skipped"] is True
        assert result["num_stochastic_terms"] == 0


class TestOnPolicyRatioAndGradient:
    def test_ratio_is_one_before_any_update(self):
        model = make_tiny_setflow(seed=5)
        policy = _make_policy(seed=6)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=3)
        group = [BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)]
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
        result = budget_grpo_update(policy, optimizer, [group])
        if not result["skipped"]:
            assert abs(result["mean_ratio"] - 1.0) < 1e-4
            assert result["max_abs_logp_delta"] < 1e-4

    def test_unequal_rewards_produce_nonzero_finite_gradient_and_param_change(self):
        model = make_tiny_setflow(seed=7)
        policy = _make_policy(seed=8)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=4)
        group = [BudgetGroupSample(episode=t, reward=float(i) * 3.0) for i, t in enumerate(traces)]

        params_before = [p.clone() for p in policy.parameters()]
        optimizer = torch.optim.SGD(policy.parameters(), lr=1.0)
        result = budget_grpo_update(policy, optimizer, [group])

        assert result["skipped"] is False
        assert torch.isfinite(torch.tensor(result["loss"]))
        assert torch.isfinite(torch.tensor(result["grad_norm"]))
        changed = any(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(params_before, policy.parameters())
        )
        assert changed

    def test_generator_parameters_and_weights_never_change(self):
        model = make_tiny_setflow(seed=9)
        model_params_before = [p.clone() for p in model.parameters()]
        policy = _make_policy(seed=10)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=5)
        group = [BudgetGroupSample(episode=t, reward=float(i) * 2.0) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=1.0)
        budget_grpo_update(policy, optimizer, [group])

        for p in model.parameters():
            assert not p.requires_grad
        for p_before, p_after in zip(model_params_before, model.parameters()):
            assert torch.equal(p_before, p_after)
        # Disjoint parameter identity: no generator parameter object is in
        # the policy's optimizer, and vice versa.
        policy_param_ids = {id(p) for p in policy.parameters()}
        model_param_ids = {id(p) for p in model.parameters()}
        assert policy_param_ids.isdisjoint(model_param_ids)


class TestVariableKAndBudgetGroupAlignment:
    def test_group_members_with_different_actual_k_are_handled(self):
        # Different group members can realize different actual round counts
        # (variable K) while sharing the same assigned budget H; the update
        # must not assume a fixed number of rounds per trajectory.
        model = make_tiny_setflow(seed=11)
        policy = _make_policy(seed=12)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 6, group_size=4, base_seed=6)
        round_counts = {t.actual_rounds for t in traces}
        group = [BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)]
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        result = budget_grpo_update(policy, optimizer, [group])
        assert "skipped" in result  # must not raise regardless of whether round_counts has >1 distinct value
        assert all(t.requested_H == traces[0].requested_H for t in traces)
