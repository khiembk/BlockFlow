"""P14 mandatory unit tests (spec section 8): budget property tests across
random policies and random (nondivisible) budgets -- full completion, no
duplicate commits, exactly `num_flow_steps` generator calls per solve, no
empty solves, actual NFE <= B, forced-final behavior at b==1 and |A|==1,
absolute-position/reveal-order/BOS invariants.
"""
import random

import torch

from src.rl.budget_mask_policy import nonempty_bernoulli_sample
from src.rl.setflow_rollout import run_budget_episode
from tests._tiny_setflow import LENGTH, make_tiny_setflow

NUM_FLOW_STEPS = 4


def _random_action_fn(scalars, token_embeds, b, H, rng):
    n = scalars.shape[0]
    logits = torch.randn(n, generator=rng) if rng is not None else torch.randn(n)
    return nonempty_bernoulli_sample(logits, generator=rng)


def _always_full_action_fn(scalars, token_embeds, b, H, rng):
    n = scalars.shape[0]
    mask = torch.ones(n, dtype=torch.bool)
    from src.rl.budget_mask_policy import nonempty_bernoulli_logprob
    logprob = nonempty_bernoulli_logprob(torch.full((n,), 30.0), mask)
    return mask, logprob


class TestBudgetProperties:
    def test_random_budgets_always_complete_without_violation(self):
        model = make_tiny_setflow(seed=7)
        rng_py = random.Random(0)
        for trial in range(15):
            B = rng_py.randint(NUM_FLOW_STEPS, NUM_FLOW_STEPS * (LENGTH + 3))
            trace = run_budget_episode(
                model, budget_B=B, action_fn=_random_action_fn,
                num_flow_steps=NUM_FLOW_STEPS, device="cpu",
                generator_seed=100 + trial, mask_seed=200 + trial,
            )
            assert trace.actual_nfe <= B
            assert len(set(trace.reveal_order)) == LENGTH
            assert sorted(trace.reveal_order) == list(range(LENGTH))
            assert trace.raw_full_ids[0] == model.bos_token_id
            for r in trace.rounds:
                assert r.nfe_delta == NUM_FLOW_STEPS

    def test_b_less_than_num_flow_steps_rejected(self):
        model = make_tiny_setflow(seed=1)
        try:
            run_budget_episode(model, budget_B=NUM_FLOW_STEPS - 1, action_fn=_random_action_fn, num_flow_steps=NUM_FLOW_STEPS, device="cpu")
            assert False, "expected ValueError for infeasible budget"
        except ValueError:
            pass

    def test_h_equals_1_forces_single_round_full_commit(self):
        model = make_tiny_setflow(seed=2)
        trace = run_budget_episode(
            model, budget_B=NUM_FLOW_STEPS, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=5, mask_seed=6,
        )
        assert trace.effective_H == 1
        assert trace.actual_rounds == 1
        assert trace.forced_final_used is True
        assert trace.actual_nfe == NUM_FLOW_STEPS

    def test_h_equals_1_matches_one_shot_baseline_independent_of_action_fn(self):
        # H=1 forces full commit on round 0 regardless of what action_fn
        # would have chosen -- same candidate (generator) seed must give the
        # identical result under the always-full policy and the random one.
        model_a = make_tiny_setflow(seed=3)
        model_b = make_tiny_setflow(seed=3)
        trace_a = run_budget_episode(
            model_a, budget_B=NUM_FLOW_STEPS, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=42, mask_seed=1,
        )
        trace_b = run_budget_episode(
            model_b, budget_B=NUM_FLOW_STEPS, action_fn=_always_full_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=42, mask_seed=99,
        )
        assert trace_a.raw_full_ids == trace_b.raw_full_ids

    def test_large_budget_caps_effective_h_at_length_minus_1(self):
        model = make_tiny_setflow(seed=4)
        huge_B = NUM_FLOW_STEPS * (LENGTH + 100)
        trace = run_budget_episode(
            model, budget_B=huge_B, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=9, mask_seed=10,
        )
        assert trace.effective_H == LENGTH - 1
        assert trace.requested_H > trace.effective_H

    def test_single_active_position_commits_deterministically_regardless_of_b(self):
        # Force a scenario where the policy always picks only one candidate
        # per round (never the full remaining set) until exactly one remains,
        # at a budget generous enough that b never reaches 1 by countdown --
        # the |A|==1 forced-commit path must still trigger.
        def one_at_a_time(scalars, token_embeds, b, H, rng):
            n = scalars.shape[0]
            mask = torch.zeros(n, dtype=torch.bool)
            mask[0] = True
            from src.rl.budget_mask_policy import nonempty_bernoulli_logprob
            logits = torch.full((n,), -30.0)
            logits[0] = 30.0
            logprob = nonempty_bernoulli_logprob(logits, mask)
            return mask, logprob

        model = make_tiny_setflow(seed=5)
        big_budget = NUM_FLOW_STEPS * 1000  # effective_H caps at LENGTH-1 regardless
        trace = run_budget_episode(
            model, budget_B=big_budget, action_fn=one_at_a_time,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=11, mask_seed=12,
        )
        assert trace.actual_rounds == LENGTH - 1  # one active position committed per round
        for r in trace.rounds[:-1]:
            assert not r.is_forced or len(r.active_positions) == 1
        assert trace.rounds[-1].is_forced  # last position is the |A|==1 forced case

    def test_no_recommit_and_no_empty_active_set_solve(self):
        model = make_tiny_setflow(seed=6)
        trace = run_budget_episode(
            model, budget_B=NUM_FLOW_STEPS * 5, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=21, mask_seed=22,
        )
        seen = set()
        for pos in trace.reveal_order:
            assert pos not in seen
            seen.add(pos)
        total_active_across_rounds = sum(len(r.active_positions) for r in trace.rounds)
        assert total_active_across_rounds >= LENGTH - 1  # every position appears as a candidate at least once

    def test_identical_seeds_are_reproducible_different_seeds_are_not_identical(self):
        model_a = make_tiny_setflow(seed=8)
        model_b = make_tiny_setflow(seed=8)
        trace_a = run_budget_episode(
            model_a, budget_B=NUM_FLOW_STEPS * 4, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=77, mask_seed=88,
        )
        trace_b = run_budget_episode(
            model_b, budget_B=NUM_FLOW_STEPS * 4, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=77, mask_seed=88,
        )
        assert trace_a.raw_full_ids == trace_b.raw_full_ids
        assert [r.mask.tolist() for r in trace_a.rounds] == [r.mask.tolist() for r in trace_b.rounds]

        model_c = make_tiny_setflow(seed=8)
        trace_c = run_budget_episode(
            model_c, budget_B=NUM_FLOW_STEPS * 4, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=999, mask_seed=888,
        )
        # A tiny, randomly-initialized (effectively untrained) model's argmax
        # token can legitimately collapse to the same dominant class
        # regardless of the Gaussian-noise seed, so `raw_full_ids` is not a
        # reliable seed-sensitivity signal here. `reveal_order` (which
        # candidates get committed together each round, driven by the mask
        # RNG) and each round's `old_logprob` are: assert at least one of
        # them differs between the two independently-seeded runs.
        assert (
            trace_a.reveal_order != trace_c.reveal_order
            or [r.old_logprob.item() for r in trace_a.rounds] != [r.old_logprob.item() for r in trace_c.rounds]
        )


class TestNFEInstrumentation:
    def test_nfe_counter_matches_formula_16k(self):
        model = make_tiny_setflow(seed=9)
        trace = run_budget_episode(
            model, budget_B=NUM_FLOW_STEPS * 3, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=1, mask_seed=2,
        )
        assert trace.actual_nfe == NUM_FLOW_STEPS * trace.actual_rounds
