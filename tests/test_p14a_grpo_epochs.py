"""P14a mandatory tests: multi-epoch GRPO support. Toy data only (synthetic
rollout traces built directly, not real generator calls). Verifies the
fixed group denominator and forced-decision exclusion are preserved, and
that old_logprob/advantages stay frozen across epochs (NOT re-derived from
the previous epoch's updated policy -- that would be a different,
sequential-PPO algorithm, not what the spec asks for).
"""
import torch

from src.rl.budget_grpo import BudgetGroupSample, budget_grpo_update
from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_rollout import run_budget_episode
from src.rl.budget_mask_policy import nonempty_bernoulli_sample
from tests._tiny_setflow import make_tiny_setflow

NUM_FLOW_STEPS = 4
EMBED_DIM = 8


def _make_policy(seed=0):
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


class TestEpochsDefaultBehaviorUnchanged:
    def test_epochs_1_has_ratio_exactly_1_and_inactive_clipping(self):
        model = make_tiny_setflow(seed=1)
        policy = _make_policy(seed=2)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=1)
        group = [BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)

        result = budget_grpo_update(policy, optimizer, [group], epochs=1)
        assert len(result["epochs"]) == 1
        if not result["skipped"]:
            assert abs(result["mean_ratio"] - 1.0) < 1e-5
            assert result["clip_fraction"] == 0.0  # clipping provably inactive on a fresh single pass

    def test_default_epochs_is_1_when_unspecified(self):
        model = make_tiny_setflow(seed=3)
        policy = _make_policy(seed=4)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=2)
        group = [BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        result = budget_grpo_update(policy, optimizer, [group])  # no epochs kwarg
        assert len(result["epochs"]) == 1


class TestMultiEpoch:
    def test_epochs_2_runs_two_passes_with_frozen_old_logprob(self):
        model = make_tiny_setflow(seed=5)
        policy = _make_policy(seed=6)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=3)
        group = [BudgetGroupSample(episode=t, reward=float(i) * 2.0) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=1.0)

        result = budget_grpo_update(policy, optimizer, [group], epochs=2)
        assert result["skipped"] is False
        assert len(result["epochs"]) == 2
        epoch0, epoch1 = result["epochs"]
        # Epoch 0 (first pass, old_logprob == current behavior logprob): ratio == 1.
        assert abs(epoch0["mean_ratio"] - 1.0) < 1e-5
        # Epoch 1 (after epoch 0's step moved the params): ratio generally
        # drifts away from 1 now that params != the frozen behavior policy.
        assert epoch1["mean_ratio"] != epoch0["mean_ratio"]

    def test_epochs_2_matches_two_separate_calls_on_the_same_frozen_trace(self):
        # `old_logprob` lives on each RoundRecord and is NEVER rewritten by
        # `budget_grpo_update` (only read) -- so calling it with `epochs=1`
        # TWICE in a row on the SAME (unrecomputed) trace object is, by
        # construction, mathematically identical to one `epochs=2` call:
        # both re-score against the exact same frozen behavior-policy
        # logprob from the original rollout, not a refreshed one. This is a
        # consistency guarantee, not a coincidence -- verify it holds
        # exactly (same final parameters from identical starting
        # conditions and data).
        model = make_tiny_setflow(seed=7)

        policy_multi = _make_policy(seed=8)
        traces = _collect_group(model, policy_multi, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=4)
        group_multi = [BudgetGroupSample(episode=t, reward=float(i) * 2.0) for i, t in enumerate(traces)]
        opt_multi = torch.optim.SGD(policy_multi.parameters(), lr=1.0)
        budget_grpo_update(policy_multi, opt_multi, [group_multi], epochs=2)

        policy_twice = _make_policy(seed=8)  # identical init
        traces2 = _collect_group(model, policy_twice, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=4)
        group_twice = [BudgetGroupSample(episode=t, reward=float(i) * 2.0) for i, t in enumerate(traces2)]
        opt_twice = torch.optim.SGD(policy_twice.parameters(), lr=1.0)
        budget_grpo_update(policy_twice, opt_twice, [group_twice], epochs=1)
        budget_grpo_update(policy_twice, opt_twice, [group_twice], epochs=1)  # same group_twice -- old_logprob unchanged

        params_multi = [p.clone() for p in policy_multi.parameters()]
        params_twice = [p.clone() for p in policy_twice.parameters()]
        for a, b in zip(params_multi, params_twice):
            assert torch.allclose(a, b, atol=1e-6)

    def test_fixed_denominator_preserved_across_epochs(self):
        model = make_tiny_setflow(seed=9)
        policy = _make_policy(seed=10)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=5)
        group = [BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.5)
        result = budget_grpo_update(policy, optimizer, [group], epochs=3)
        for epoch in result["epochs"]:
            if not epoch.get("skipped", False):
                assert epoch["group_size"] == 4
                assert epoch["num_groups"] == 1

    def test_forced_decisions_excluded_every_epoch(self):
        # H=1 forces the only round -- zero stochastic decisions regardless
        # of epoch count.
        model = make_tiny_setflow(seed=11)
        policy = _make_policy(seed=12)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS, group_size=4, base_seed=6)
        group = [BudgetGroupSample(episode=t, reward=float(i)) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.5)
        result = budget_grpo_update(policy, optimizer, [group], epochs=3)
        assert result["skipped"] is True
        assert result["num_stochastic_terms"] == 0

    def test_equal_rewards_skip_regardless_of_epochs(self):
        model = make_tiny_setflow(seed=13)
        policy = _make_policy(seed=14)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=7)
        group = [BudgetGroupSample(episode=t, reward=5.0) for t in traces]
        params_before = [p.clone() for p in policy.parameters()]
        optimizer = torch.optim.SGD(policy.parameters(), lr=1.0)
        result = budget_grpo_update(policy, optimizer, [group], epochs=3)
        assert result["skipped"] is True
        for p_before, p_after in zip(params_before, policy.parameters()):
            assert torch.equal(p_before, p_after)

    def test_each_epoch_logs_ratio_clip_fraction_grad_norm(self):
        model = make_tiny_setflow(seed=15)
        policy = _make_policy(seed=16)
        traces = _collect_group(model, policy, budget_B=NUM_FLOW_STEPS * 4, group_size=4, base_seed=8)
        group = [BudgetGroupSample(episode=t, reward=float(i) * 3.0) for i, t in enumerate(traces)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.3)
        result = budget_grpo_update(policy, optimizer, [group], epochs=2)
        for epoch in result["epochs"]:
            if not epoch.get("skipped", False):
                assert "mean_ratio" in epoch
                assert "clip_fraction" in epoch
                assert "grad_norm" in epoch
                assert "epoch" in epoch
