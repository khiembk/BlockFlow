"""P14c mandatory regression + new tests (spec section 6.1-6.2): exhaustive
brute-force verification of the mandatory-prefix feasibility rule, the
partial-forced Bernoulli mask distribution's normalization/gradient
properties, the deeper policy's exact parameter count and dispatch logic,
full-episode integration tests against the tiny CPU `SetFlow` fixture, and
schedule/seeding determinism properties the real 2-GPU training run depends
on. All CPU-only, no checkpoint/GPU required (GPU smoke tests are a
separate, later step -- see docs/p14c_adaptive_grpo_2xa40.md)."""
import itertools
import random

import pytest
import torch

from src.rl.adaptive_grpo import AdaptiveGroupSample, adaptive_grpo_update
from src.rl.adaptive_window import assert_initial_state_feasible_adaptive, mandatory_prefix, min_rounds
from src.rl.budget_mask_policy import (
    BudgetMaskPolicy,
    nonempty_bernoulli_logprob,
    partial_forced_bernoulli_logprob,
    partial_forced_bernoulli_sample,
)
from src.rl.local_window import eligible_positions
from src.rl.setflow_rollout import LocalAdaptiveEpisodeTrace, LocalAdaptiveRoundRecord, run_local_adaptive_episode
from tests._tiny_setflow import LENGTH, make_tiny_setflow


# ---------------------------------------------------------------------------
# src.rl.adaptive_window: exhaustive brute-force verification
# ---------------------------------------------------------------------------


def _brute_force_feasible_subsets(U, W, b):
    """Every nonempty subset S of eligible_positions(U, W) such that U - S
    is completable within b-1 rounds, found by direct enumeration (NOT via
    mandatory_prefix) -- the independent ground truth to compare against."""
    E = eligible_positions(U, W)
    feasible = []
    for size in range(1, len(E) + 1):
        for combo in itertools.combinations(E, size):
            S = set(combo)
            if min_rounds(sorted(U - S), W) <= b - 1:
                feasible.append(S)
    return E, feasible


class TestMandatoryPrefixExhaustive:
    @pytest.mark.parametrize("trial_seed", range(40))
    def test_prefix_rule_matches_brute_force_over_all_nonempty_subsets(self, trial_seed):
        rng = random.Random(trial_seed)
        U = set(rng.sample(range(1, 18), rng.randint(1, 9)))
        W = rng.randint(1, 5)
        needed = min_rounds(sorted(U), W)
        b = rng.randint(needed, needed + 2)

        E, r = mandatory_prefix(U, W, b)
        _, brute_feasible = _brute_force_feasible_subsets(U, W, b)
        mandatory_set = set(E[:r])

        # Ground truth: exactly the nonempty supersets of mandatory_set are feasible.
        all_nonempty_subsets = [
            set(c) for size in range(1, len(E) + 1) for c in itertools.combinations(E, size)
        ]
        expected_feasible = [s for s in all_nonempty_subsets if mandatory_set.issubset(s)]
        assert sorted(map(frozenset, brute_feasible)) == sorted(map(frozenset, expected_feasible))

    def test_holes_in_U_are_handled(self):
        U = {1, 2, 5, 6, 9}  # holes at 3,4,7,8
        W = 4
        needed = min_rounds(sorted(U), W)
        E, r = mandatory_prefix(U, W, needed)
        assert E == [1, 2]  # eligible = positions in [1, 1+4) = {1,2} (5 is excluded, half-open window)
        assert 0 <= r <= len(E)

    def test_b_equals_1_forces_full_mandatory_window(self):
        U = {1, 2, 3}
        W = 4
        E, r = mandatory_prefix(U, W, 1)
        assert E == [1, 2, 3]
        assert r == len(E) == 3  # spec: "At b=1 every remaining position must be in E and all are mandatory"

    def test_n_equals_1_mandatory_or_not_is_still_the_single_position(self):
        U = {7}
        E, r = mandatory_prefix(U, 32, 1)
        assert E == [7]
        assert r == 1

    def test_initial_canvas_g_is_4_for_length_128_window_32(self):
        assert min_rounds(list(range(1, 128)), 32) == 4
        assert_initial_state_feasible_adaptive(128, 4, 32)
        with pytest.raises(AssertionError):
            assert_initial_state_feasible_adaptive(128, 3, 32)

    def test_infeasible_initial_state_raises_not_silently_widens(self):
        with pytest.raises(AssertionError):
            mandatory_prefix({1, 2, 3, 4, 5}, 1, 1)  # W=1: only 1 position/round feasible, 5 needed, b=1


# ---------------------------------------------------------------------------
# Partial-forced Bernoulli distribution: normalization, gradients, extremes
# ---------------------------------------------------------------------------


class TestPartialForcedBernoulli:
    def test_normalizes_to_one_over_optional_suffix(self):
        torch.manual_seed(0)
        n, r = 5, 2
        logits = torch.randn(n)
        total_prob = 0.0
        for combo in itertools.product([False, True], repeat=n - r):
            mask = torch.cat([torch.ones(r, dtype=torch.bool), torch.tensor(combo, dtype=torch.bool)])
            total_prob += float(torch.exp(partial_forced_bernoulli_logprob(logits, r, mask)))
        assert total_prob == pytest.approx(1.0, abs=1e-5)

    def test_r_zero_delegates_to_nonempty_bernoulli_exactly(self):
        torch.manual_seed(1)
        logits = torch.randn(6)
        mask = torch.tensor([False, True, False, True, False, False])
        lp_partial = partial_forced_bernoulli_logprob(logits, 0, mask)
        lp_direct = nonempty_bernoulli_logprob(logits, mask)
        assert torch.allclose(lp_partial, lp_direct)

    def test_extreme_logits_are_finite(self):
        logits = torch.tensor([30.0, -30.0, -80.0, 80.0, 0.0])
        candidate_masks = [
            torch.tensor([True, True, False, False, True]),
            torch.tensor([True, True, True, True, True]),
            torch.tensor([True, True, False, True, False]),
        ]
        for r in (0, 1, 2):
            for mask in candidate_masks:
                if r > 0 and not bool(mask[:r].all()):
                    continue
                lp = partial_forced_bernoulli_logprob(logits, r, mask)
                assert torch.isfinite(lp)
                mask2, lp2 = partial_forced_bernoulli_sample(logits, r, generator=torch.Generator().manual_seed(0))
                assert torch.isfinite(lp2)

    def test_sample_replay_agreement_many_seeds(self):
        for seed in range(30):
            gen = torch.Generator().manual_seed(seed)
            n, r = 6, 2
            logits = torch.randn(n, generator=gen)
            mask, lp_sample = partial_forced_bernoulli_sample(logits, r, generator=gen)
            lp_replay = partial_forced_bernoulli_logprob(logits, r, mask)
            assert torch.allclose(lp_sample, lp_replay, atol=1e-6)

    def test_zero_direct_gradient_score_for_mandatory_bits(self):
        n, r = 6, 3
        logits = torch.randn(n, requires_grad=True)
        mask = torch.tensor([True, True, True, False, True, False])
        lp = partial_forced_bernoulli_logprob(logits, r, mask)
        lp.backward()
        assert torch.allclose(logits.grad[:r], torch.zeros(r))
        assert not torch.allclose(logits.grad[r:], torch.zeros(n - r))  # optional bits DO get gradient

    def test_partially_forced_action_with_no_optional_bits_selected_is_valid(self):
        n, r = 5, 2
        logits = torch.full((n,), -10.0)  # push optional bits strongly toward False
        mask_mandatory_only = torch.tensor([True, True, False, False, False])
        lp = partial_forced_bernoulli_logprob(logits, r, mask_mandatory_only)
        assert torch.isfinite(lp)
        assert lp.item() < 0.0  # a real, nonzero-but-valid log probability

        # Over many samples with strongly-negative optional logits, the
        # mandatory-only (no optional bits) outcome must actually occur.
        seen_mandatory_only = False
        for seed in range(200):
            gen = torch.Generator().manual_seed(seed)
            mask, _ = partial_forced_bernoulli_sample(logits, r, generator=gen)
            if not bool(mask[r:].any()):
                seen_mandatory_only = True
                break
        assert seen_mandatory_only

    def test_rejects_mask_violating_mandatory_prefix(self):
        logits = torch.randn(5)
        bad_mask = torch.tensor([True, False, True, True, True])  # position 1 (mandatory) is False
        with pytest.raises(ValueError):
            partial_forced_bernoulli_logprob(logits, 2, bad_mask)

    def test_r_out_of_range_rejected(self):
        logits = torch.randn(4)
        with pytest.raises(ValueError):
            partial_forced_bernoulli_sample(logits, 4)  # r must be < n
        with pytest.raises(ValueError):
            partial_forced_bernoulli_sample(logits, -1)


# ---------------------------------------------------------------------------
# BudgetMaskPolicy: exact param count, adaptive dispatch, budget prior
# ---------------------------------------------------------------------------


class TestBudgetMaskPolicyAdaptive:
    def test_exact_trainable_param_count(self):
        policy = BudgetMaskPolicy(token_embed_dim=768, num_scalar_features=12, hidden_dim=218, residual_blocks=2)
        n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        assert n_params == 505_325

    def test_old_style_config_unaffected_by_residual_blocks_default(self):
        policy = BudgetMaskPolicy(token_embed_dim=768, num_scalar_features=12, hidden_dim=300)
        assert len(policy.blocks) == 0
        n_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        assert n_params == 505_201  # matches the P14a-era checkpoint size

    def test_zero_init_head_matches_budget_prior_exactly_at_init(self):
        policy = BudgetMaskPolicy(token_embed_dim=8, num_scalar_features=12, hidden_dim=16, residual_blocks=2)
        A, n, b, H = 20, 5, 8, 32
        scalars = torch.randn(n, 12)
        token_embeds = torch.randn(n, 8)
        logits = policy.compute_adaptive_logits(token_embeds, scalars, b, H, A, n)
        expected = policy._budget_prior_logit(b, A=A, n=n)
        assert torch.allclose(logits, torch.full((n,), expected), atol=1e-6)

    def test_common_logit_bias_changes_expected_committed_size(self):
        """Spec section 4: 'Conditioning changes its actual expected size.'
        -- a shift applied uniformly to the logits (standing in for a
        trained residual that has moved away from zero) must move the mean
        realized action size, confirming the budget prior is not somehow
        nullified downstream."""
        n, r = 6, 1
        base_logits = torch.zeros(n)

        def mean_size(bias, trials=400):
            total = 0
            for seed in range(trials):
                gen = torch.Generator().manual_seed(seed)
                mask, _ = partial_forced_bernoulli_sample(base_logits + bias, r, generator=gen)
                total += int(mask.sum())
            return total / trials

        low = mean_size(-3.0)
        high = mean_size(3.0)
        assert high > low + 1.0

    def test_deterministic_dispatch_for_n_leq_1_or_r_geq_n(self):
        policy = BudgetMaskPolicy(token_embed_dim=8, num_scalar_features=12, hidden_dim=16, residual_blocks=2)
        scalars = torch.randn(1, 12)
        token_embeds = torch.randn(1, 8)
        mask, lp = policy.sample_adaptive_action(scalars, token_embeds, b=4, H=32, A=1, r=0, n=1)
        assert bool(mask.all()) and float(lp) == 0.0

        scalars3 = torch.randn(3, 12)
        token_embeds3 = torch.randn(3, 8)
        mask3, lp3 = policy.sample_adaptive_action(scalars3, token_embeds3, b=1, H=32, A=3, r=3, n=3)
        assert bool(mask3.all()) and float(lp3) == 0.0

    def test_finite_gradients_after_grpo_step(self):
        torch.manual_seed(0)
        policy = BudgetMaskPolicy(token_embed_dim=8, num_scalar_features=12, hidden_dim=16, residual_blocks=2)
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)

        def make_episode(seed):
            gen = torch.Generator().manual_seed(seed)
            n, r = 5, 2
            scalars = torch.randn(n, 12, generator=gen)
            token_embeds = torch.randn(n, 8, generator=gen)
            mask, old_logprob = policy.sample_adaptive_action(scalars, token_embeds, 4, 32, 20, r, n, generator=gen)
            rec = LocalAdaptiveRoundRecord(
                round_idx=0, eligible_positions=list(range(n)), r=r, n=n, A_before=20, b_before=4, H=32,
                scalars=scalars, token_embeds=token_embeds, endpoint_logp_all=torch.zeros(n),
                argmax_ids=torch.zeros(n, dtype=torch.long), mask=mask, committed_positions=[],
                old_logprob=old_logprob.detach(), is_deterministic=False, policy_version=0, nfe_delta=16,
            )
            return LocalAdaptiveEpisodeTrace(
                raw_full_ids=[], reveal_order=[], rounds=[rec], requested_H=32, effective_H=32, W=32,
                actual_rounds=1, actual_nfe=16, generator_seed=seed, mask_seed=seed, policy_version=0,
                elapsed_sec=0.0, decoded_text="x",
            )

        group = [AdaptiveGroupSample(episode=make_episode(i), reward=float(i)) for i in range(4)]
        before = [p.detach().clone() for p in policy.parameters()]
        stats = adaptive_grpo_update(policy, opt, [group], epochs=1)
        assert stats["skipped"] is False
        for p in policy.parameters():
            assert torch.isfinite(p).all()
        after = [p.detach().clone() for p in policy.parameters()]
        assert any(not torch.allclose(b, a) for b, a in zip(before, after))  # params actually moved

    def test_fully_deterministic_episode_excluded_from_surrogate(self):
        torch.manual_seed(0)
        policy = BudgetMaskPolicy(token_embed_dim=8, num_scalar_features=12, hidden_dim=16, residual_blocks=2)
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
        n = 1
        scalars = torch.randn(n, 12)
        token_embeds = torch.randn(n, 8)
        mask, old_logprob = policy.sample_adaptive_action(scalars, token_embeds, 1, 32, 1, 1, n)
        assert float(old_logprob) == 0.0
        rec = LocalAdaptiveRoundRecord(
            round_idx=0, eligible_positions=[1], r=1, n=1, A_before=1, b_before=1, H=32,
            scalars=scalars, token_embeds=token_embeds, endpoint_logp_all=torch.zeros(n),
            argmax_ids=torch.zeros(n, dtype=torch.long), mask=mask, committed_positions=[1],
            old_logprob=old_logprob.detach(), is_deterministic=True, policy_version=0, nfe_delta=16,
        )
        episode = LocalAdaptiveEpisodeTrace(
            raw_full_ids=[], reveal_order=[], rounds=[rec], requested_H=32, effective_H=32, W=32,
            actual_rounds=1, actual_nfe=16, generator_seed=0, mask_seed=0, policy_version=0,
            elapsed_sec=0.0, decoded_text="x",
        )
        group = [AdaptiveGroupSample(episode=episode, reward=float(i)) for i in range(4)]
        stats = adaptive_grpo_update(policy, opt, [group], epochs=1)
        assert stats["skipped"] is True
        assert stats["reason"] == "no stochastic decisions with nonzero advantage"


# ---------------------------------------------------------------------------
# run_local_adaptive_episode: full integration against the tiny CPU SetFlow
# ---------------------------------------------------------------------------


def _random_action_fn_factory(py_seed):
    py_rng = random.Random(py_seed)

    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        if r >= n:
            mask = torch.ones(n, dtype=torch.bool)
            return mask, torch.tensor(0.0)
        mask = torch.zeros(n, dtype=torch.bool)
        mask[:r] = True
        for i in range(r, n):
            mask[i] = py_rng.random() < 0.5
        if r == 0 and not bool(mask.any()):
            mask[0] = True  # the real nonempty-Bernoulli sampler guarantees this; this stand-in must too
        from src.rl.budget_mask_policy import partial_forced_bernoulli_logprob

        logits = torch.zeros(n)
        lp = partial_forced_bernoulli_logprob(logits, r, mask)
        return mask, lp

    return action_fn


class TestRunLocalAdaptiveEpisodeIntegration:
    def test_full_coverage_no_repeats_no_overspend(self):
        model = make_tiny_setflow(seed=40)
        action_fn = _random_action_fn_factory(41)
        trace = run_local_adaptive_episode(
            model, H=4, W=4, action_fn=action_fn, num_flow_steps=4, device="cpu",
            generator_seed=42, mask_seed=43,
        )
        assert sorted(trace.reveal_order) == list(range(LENGTH))
        assert trace.actual_nfe == 4 * trace.actual_rounds
        assert trace.actual_nfe <= 4 * trace.effective_H
        seen = set()
        for r in trace.rounds:
            for p in r.committed_positions:
                assert p not in seen
                seen.add(p)
            assert len(r.eligible_positions) <= 4

    def test_early_completion_possible_with_aggressive_commits(self):
        model = make_tiny_setflow(seed=44)

        def greedy_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
            mask = torch.ones(n, dtype=torch.bool)  # always commit the whole eligible window
            from src.rl.budget_mask_policy import partial_forced_bernoulli_logprob

            lp = partial_forced_bernoulli_logprob(torch.zeros(n), r, mask) if r < n else torch.tensor(0.0)
            return mask, lp

        trace = run_local_adaptive_episode(
            model, H=8, W=4, action_fn=greedy_action_fn, num_flow_steps=4, device="cpu",
            generator_seed=45, mask_seed=46,
        )
        assert trace.actual_rounds < trace.effective_H  # finished early, well under the H=8 cap
        assert sorted(trace.reveal_order) == list(range(LENGTH))

    def test_different_cardinalities_from_identical_flexible_state(self):
        """From the SAME (U, W, b) state, sampling with different optional-bit
        outcomes must be able to produce different committed cardinalities
        (not always exactly r, not always exactly n)."""
        from src.rl.adaptive_window import mandatory_prefix

        U = set(range(1, 8))
        W = 4
        b = 4
        E, r = mandatory_prefix(U, W, b)
        n = len(E)
        assert 0 <= r < n  # a genuinely flexible (non-degenerate) state for this test to be meaningful

        sizes = set()
        for seed in range(100):
            gen = torch.Generator().manual_seed(seed)
            mask, _ = partial_forced_bernoulli_sample(torch.zeros(n), r, generator=gen)
            sizes.add(int(mask.sum()))
        assert len(sizes) > 1  # cardinality actually varies, not a fixed schedule

    def test_reproducible_with_same_seeds(self):
        model_a = make_tiny_setflow(seed=50)
        model_b = make_tiny_setflow(seed=50)
        action_fn_a = _random_action_fn_factory(51)
        action_fn_b = _random_action_fn_factory(51)
        trace_a = run_local_adaptive_episode(model_a, H=4, W=4, action_fn=action_fn_a, num_flow_steps=4, device="cpu", generator_seed=52, mask_seed=53)
        trace_b = run_local_adaptive_episode(model_b, H=4, W=4, action_fn=action_fn_b, num_flow_steps=4, device="cpu", generator_seed=52, mask_seed=53)
        assert trace_a.raw_full_ids == trace_b.raw_full_ids

    def test_generator_weights_unchanged_by_rollout(self):
        model = make_tiny_setflow(seed=54)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        action_fn = _random_action_fn_factory(55)
        run_local_adaptive_episode(model, H=4, W=4, action_fn=action_fn, num_flow_steps=4, device="cpu", generator_seed=56, mask_seed=57)
        after = model.state_dict()
        for k in before:
            assert torch.equal(before[k], after[k]), f"frozen generator parameter {k} changed during rollout"

    def test_mask_violating_mandatory_prefix_raises(self):
        model = make_tiny_setflow(seed=58)

        def bad_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
            mask = torch.zeros(n, dtype=torch.bool)
            if n > 0:
                mask[-1] = True  # never satisfies a mandatory prefix with r>0
            return mask, torch.tensor(0.0)

        with pytest.raises((RuntimeError, AssertionError)):
            run_local_adaptive_episode(model, H=2, W=4, action_fn=bad_action_fn, num_flow_steps=4, device="cpu", generator_seed=59, mask_seed=60)

    def test_existing_budget_and_local_window_paths_untouched(self):
        import inspect

        from src.rl.setflow_rollout import run_budget_episode, run_local_window_episode

        assert run_budget_episode is not run_local_adaptive_episode
        assert run_local_window_episode is not run_local_adaptive_episode
        budget_src = inspect.getsource(run_budget_episode)
        window_src = inspect.getsource(run_local_window_episode)
        assert "mandatory_prefix" not in budget_src and "mandatory_prefix" not in window_src


# ---------------------------------------------------------------------------
# H-target sequence / seeding determinism (training-loop-level properties)
# ---------------------------------------------------------------------------


class TestHTargetSequenceAndSeeding:
    def test_exact_750_750_split(self):
        from scripts.rl.train_grpo_setflow_budget import _build_h_target_sequence

        seq = _build_h_target_sequence(seed=1234, h_values=[32, 64], per_h_count=750)
        assert len(seq) == 1500
        assert seq.count(32) == 750
        assert seq.count(64) == 750

    def test_deterministic_given_same_seed(self):
        from scripts.rl.train_grpo_setflow_budget import _build_h_target_sequence

        seq_a = _build_h_target_sequence(seed=7, h_values=[32, 64], per_h_count=10)
        seq_b = _build_h_target_sequence(seed=7, h_values=[32, 64], per_h_count=10)
        assert seq_a == seq_b  # resumed runs regenerate the identical sequence

    def test_different_seeds_give_different_shuffles(self):
        from scripts.rl.train_grpo_setflow_budget import _build_h_target_sequence

        seq_a = _build_h_target_sequence(seed=1, h_values=[32, 64], per_h_count=50)
        seq_b = _build_h_target_sequence(seed=2, h_values=[32, 64], per_h_count=50)
        assert seq_a != seq_b

    def test_retry_attempts_get_fresh_seeds_not_identical_replays(self):
        from src.rl.seeding import derive_group_seeds

        seeds_attempt_1 = derive_group_seeds(run_seed=1234, global_update=5, group_index=0, H=32, group_size=4)
        seeds_attempt_2 = derive_group_seeds(run_seed=1234, global_update=6, group_index=0, H=32, group_size=4)
        assert seeds_attempt_1 != seeds_attempt_2  # different attempt_counter -> different seeds, same H
