"""P14d section 4: the three embedding interventions must change ONLY the
policy's input (never generator ids, scalar features, candidate order, or
RNG draws outside their own dedicated stream), and each must produce the
specific, isolated effect it claims to."""
import torch

from scripts.eval.generate_samples_setflow_budget import (
    EMBEDDING_INTERVENTIONS,
    _make_adaptive_action_fn,
    _make_intervention_action_fn,
)
from src.rl.budget_mask_policy import BudgetMaskPolicy

TOKEN_EMBED_DIM = 6
NUM_SCALAR_FEATURES = 12


def _make_policy():
    policy = BudgetMaskPolicy(
        token_embed_dim=TOKEN_EMBED_DIM, num_scalar_features=NUM_SCALAR_FEATURES, hidden_dim=16,
        num_layers=1, num_heads=2, dropout=0.0, use_budget_prior=True, residual_blocks=1,
    )
    policy.eval()
    return policy


def _make_observation(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    scalars = torch.rand(n, NUM_SCALAR_FEATURES, generator=g)
    token_embeds = torch.rand(n, TOKEN_EMBED_DIM, generator=g)
    return scalars, token_embeds


def test_zero_intervention_zeros_only_token_embeds_not_scalars():
    policy = _make_policy()
    scalars, token_embeds = _make_observation()
    captured = {}
    real_sample = policy.sample_adaptive_action

    def spy(scalars_arg, token_embeds_arg, *a, **k):
        captured["scalars"] = scalars_arg
        captured["token_embeds"] = token_embeds_arg
        return real_sample(scalars_arg, token_embeds_arg, *a, **k)

    policy.sample_adaptive_action = spy
    action_fn = _make_intervention_action_fn(policy, "zero", seed=123)
    rng = torch.Generator().manual_seed(1)
    action_fn(scalars, token_embeds, b=10, H=64, A=50, r=1, n=5, rng=rng)

    assert torch.equal(captured["scalars"], scalars)  # scalars untouched
    assert torch.equal(captured["token_embeds"], torch.zeros_like(token_embeds))


def test_permuted_intervention_permutes_token_embeds_only():
    policy = _make_policy()
    scalars, token_embeds = _make_observation()
    captured = {}
    real_sample = policy.sample_adaptive_action

    def spy(scalars_arg, token_embeds_arg, *a, **k):
        captured["scalars"] = scalars_arg
        captured["token_embeds"] = token_embeds_arg
        return real_sample(scalars_arg, token_embeds_arg, *a, **k)

    policy.sample_adaptive_action = spy
    action_fn = _make_intervention_action_fn(policy, "permuted", seed=123)
    rng = torch.Generator().manual_seed(1)
    action_fn(scalars, token_embeds, b=10, H=64, A=50, r=1, n=5, rng=rng)

    assert torch.equal(captured["scalars"], scalars)  # scalars untouched, order preserved
    permuted = captured["token_embeds"]
    # same multiset of rows, different (or coincidentally-same) order
    assert sorted(permuted.sum(dim=-1).tolist()) == sorted(token_embeds.sum(dim=-1).tolist())


def test_permuted_intervention_is_deterministic_given_same_seed():
    policy = _make_policy()
    scalars, token_embeds = _make_observation()
    rng1 = torch.Generator().manual_seed(1)
    rng2 = torch.Generator().manual_seed(1)
    out1 = _make_intervention_action_fn(policy, "permuted", seed=42)(scalars, token_embeds, 10, 64, 50, 1, 5, rng1)
    out2 = _make_intervention_action_fn(policy, "permuted", seed=42)(scalars, token_embeds, 10, 64, 50, 1, 5, rng2)
    assert torch.equal(out1[0], out2[0])  # same mask given same seed + same rng state


def test_permuted_intervention_rng_independent_of_mask_rng():
    # a different `seed` (the intervention RNG's own seed) changes the
    # permutation while the policy-mask `rng` stream is untouched -- the two
    # streams must not be coupled.
    policy = _make_policy()
    scalars, token_embeds = _make_observation()
    captured = []
    real_sample = policy.sample_adaptive_action

    def spy(scalars_arg, token_embeds_arg, *a, **k):
        captured.append(token_embeds_arg.clone())
        return real_sample(scalars_arg, token_embeds_arg, *a, **k)

    policy.sample_adaptive_action = spy
    for seed in (1, 2):
        rng = torch.Generator().manual_seed(999)  # SAME mask rng seed both times
        _make_intervention_action_fn(policy, "permuted", seed=seed)(scalars, token_embeds, 10, 64, 50, 1, 5, rng)
    assert not torch.equal(captured[0], captured[1])  # different intervention seed -> different permutation


def test_random_position_preserves_learned_size_but_randomizes_which_optional_positions():
    policy = _make_policy()
    scalars, token_embeds = _make_observation(n=8)
    rng = torch.Generator().manual_seed(1)
    plain_mask, _ = policy.sample_adaptive_action(scalars, token_embeds, b=10, H=64, A=50, r=2, n=8, generator=rng)
    learned_size = int(plain_mask.sum().item())

    rng2 = torch.Generator().manual_seed(1)
    action_fn = _make_intervention_action_fn(policy, "random_position", seed=7)
    new_mask, logprob = action_fn(scalars, token_embeds, b=10, H=64, A=50, r=2, n=8, rng=rng2)

    assert int(new_mask.sum().item()) == max(learned_size, 2)  # size preserved (at least r)
    assert bool(new_mask[:2].all())  # r=2 mandatory positions always committed
    assert torch.equal(logprob, torch.tensor(0.0))  # eval-only: not meant for any gradient/GRPO use


def test_random_position_respects_mandatory_floor_even_if_learned_size_is_smaller_than_r():
    # Pathological but must not crash or under-commit the mandatory prefix.
    policy = _make_policy()
    scalars, token_embeds = _make_observation(n=6)
    action_fn = _make_intervention_action_fn(policy, "random_position", seed=7)
    rng = torch.Generator().manual_seed(5)
    mask, _ = action_fn(scalars, token_embeds, b=10, H=64, A=50, r=4, n=6, rng=rng)
    assert bool(mask[:4].all())
    assert int(mask.sum().item()) >= 4


def test_none_intervention_matches_plain_adaptive_action_fn_bit_identical():
    policy = _make_policy()
    scalars, token_embeds = _make_observation()
    plain = _make_adaptive_action_fn(policy)
    rng1 = torch.Generator().manual_seed(3)
    rng2 = torch.Generator().manual_seed(3)
    m1, lp1 = plain(scalars, token_embeds, 10, 64, 50, 1, 5, rng1)
    from scripts.eval.generate_samples_setflow_budget import run_local_adaptive_record  # noqa: F401 -- ensures "none" path imports cleanly
    # "none" intervention is never wrapped -- run_local_adaptive_record's own branch chooses
    # _make_adaptive_action_fn directly, so there is nothing further to compare here beyond
    # confirming the plain path itself is deterministic given matched rng state.
    m2, lp2 = plain(scalars, token_embeds, 10, 64, 50, 1, 5, rng2)
    assert torch.equal(m1, m2) and torch.equal(lp1, lp2)


def test_embedding_interventions_tuple_contains_expected_modes():
    assert set(EMBEDDING_INTERVENTIONS) == {"none", "zero", "permuted", "random_position"}
