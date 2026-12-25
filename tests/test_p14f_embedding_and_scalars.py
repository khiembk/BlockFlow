"""P14f section 3/4: regression tests for the 15-scalar extended
observation (3 early-confidence features) and the embedding on/off gate.
All CPU-only, using the tiny SetFlow fixture, no GPU/real checkpoint
needed."""
import torch

from src.rl.budget_mask_policy import BudgetMaskPolicy, partial_forced_bernoulli_logprob
from src.rl.setflow_rollout import (
    EARLY_CONFIDENCE_CALLS,
    NUM_SCALAR_FEATURES,
    NUM_SCALAR_FEATURES_EXTENDED,
    _extract_adaptive_observation,
    run_local_adaptive_episode,
)
from tests._tiny_setflow import LENGTH, make_tiny_setflow


def _make_policy(token_embed_dim, num_scalar_features):
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=num_scalar_features, hidden_dim=16,
        num_layers=1, num_heads=2, dropout=0.0, use_budget_prior=True, residual_blocks=1,
    )
    policy.eval()
    return policy


def _always_commit_full_window_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
    mask = torch.ones(n, dtype=torch.bool)
    lp = partial_forced_bernoulli_logprob(torch.zeros(n), r, mask) if r < n else torch.tensor(0.0)
    return mask, lp


# --- legacy default / extended shape -----------------------------------


def test_legacy_default_produces_12_scalars():
    model = make_tiny_setflow(seed=1)
    trace = run_local_adaptive_episode(
        model, H=4, W=4, action_fn=_always_commit_full_window_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=2, mask_seed=3,
    )
    for r in trace.rounds:
        assert r.scalars.shape[-1] == NUM_SCALAR_FEATURES == 12


def test_extended_scalars_produces_15_columns():
    model = make_tiny_setflow(seed=1)
    trace = run_local_adaptive_episode(
        model, H=4, W=4, action_fn=_always_commit_full_window_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=2, mask_seed=3, use_extended_scalars=True,
    )
    for r in trace.rounds:
        assert r.scalars.shape[-1] == NUM_SCALAR_FEATURES_EXTENDED == 15
        assert r.n == r.scalars.shape[0] == len(r.eligible_positions)  # sparse-window alignment holds every round


def test_early_confidence_shape_mismatch_is_asserted():
    q = torch.softmax(torch.randn(1, 4, 24), dim=-1)
    bad_early_confidence = torch.rand(3, len(EARLY_CONFIDENCE_CALLS))  # wrong n (3 != 4)
    try:
        _extract_adaptive_observation(
            q, eligible_positions=[0, 1, 2, 3], f=0, A=10, n=4, b=2, H=4, r=0, W=4,
            early_confidence=bad_early_confidence,
        )
        assert False, "expected an AssertionError on early_confidence shape mismatch"
    except AssertionError:
        pass


# --- unchanged final candidates / NFE under fixed noise ------------------


def test_extended_scalars_flag_does_not_change_committed_tokens_or_nfe():
    # Same seeds, same deterministic action_fn -- enabling the probe
    # (use_extended_scalars=True) must not perturb z-noise draws (no extra
    # network calls, purely additive bookkeeping on the already-computed q).
    model_a = make_tiny_setflow(seed=10)
    model_b = make_tiny_setflow(seed=10)
    trace_legacy = run_local_adaptive_episode(
        model_a, H=4, W=4, action_fn=_always_commit_full_window_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=11, mask_seed=12, use_extended_scalars=False,
    )
    trace_extended = run_local_adaptive_episode(
        model_b, H=4, W=4, action_fn=_always_commit_full_window_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=11, mask_seed=12, use_extended_scalars=True,
    )
    assert trace_legacy.raw_full_ids == trace_extended.raw_full_ids
    assert trace_legacy.actual_nfe == trace_extended.actual_nfe
    assert trace_legacy.actual_rounds == trace_extended.actual_rounds
    for r_legacy, r_ext in zip(trace_legacy.rounds, trace_extended.rounds):
        assert torch.equal(r_legacy.argmax_ids, r_ext.argmax_ids)
        assert torch.equal(r_legacy.mask, r_ext.mask)
        assert r_legacy.nfe_delta == r_ext.nfe_delta == 16


def test_budget_completion_at_h85_w16_scale_on_tiny_canvas():
    # Exercises the exact (W, H) shape used by the P14f production configs,
    # clamped down to the tiny 8-position canvas (effective_H clamps to
    # length-1=7 automatically) -- confirms no crash and full coverage.
    model = make_tiny_setflow(seed=20)
    trace = run_local_adaptive_episode(
        model, H=85, W=16, action_fn=_always_commit_full_window_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=21, mask_seed=22, use_extended_scalars=True,
    )
    assert trace.effective_H == LENGTH - 1
    assert sorted(trace.reveal_order) == list(range(LENGTH))
    assert trace.actual_nfe <= 16 * trace.effective_H


# --- embedding gating ------------------------------------------------------


def test_embedding_disabled_zeros_token_embeds_passed_to_action_fn():
    model = make_tiny_setflow(seed=30)
    captured = []

    def spy_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        captured.append(token_embeds.clone())
        return _always_commit_full_window_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions)

    run_local_adaptive_episode(
        model, H=4, W=4, action_fn=spy_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=31, mask_seed=32, embedding_enabled=False,
    )
    assert len(captured) > 0
    for te in captured:
        assert torch.equal(te, torch.zeros_like(te))


def test_embedding_enabled_passes_real_vocab_embedding_lookup():
    model = make_tiny_setflow(seed=30)
    captured_embeds = []
    captured_ids = []

    def spy_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None):
        captured_embeds.append(token_embeds.clone())
        return _always_commit_full_window_action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions)

    # Monkeypatch-free: re-derive the expected embedding from argmax_ids stored per round after the fact.
    trace = run_local_adaptive_episode(
        model, H=4, W=4, action_fn=spy_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=31, mask_seed=32, embedding_enabled=True,
    )
    assert len(captured_embeds) == len(trace.rounds) > 0
    any_nonzero = False
    for te, r in zip(captured_embeds, trace.rounds):
        expected = model.backbone.vocab_embed(r.argmax_ids).detach().float()
        assert torch.allclose(te, expected, atol=1e-6)
        if not torch.equal(te, torch.zeros_like(te)):
            any_nonzero = True
    assert any_nonzero, "emb_on should pass through real (generally nonzero) embeddings"


def test_embedding_record_stored_matches_what_action_fn_saw_for_replay_consistency():
    # The round record IS what GRPO replay reads -- confirms rollout and
    # replay observations are byte-identical by construction (zeroing
    # happens once, before both the action_fn call and record storage).
    model = make_tiny_setflow(seed=33)
    trace = run_local_adaptive_episode(
        model, H=4, W=4, action_fn=_always_commit_full_window_action_fn, num_flow_steps=16,
        device="cpu", generator_seed=34, mask_seed=35, embedding_enabled=False,
    )
    for r in trace.rounds:
        assert torch.equal(r.token_embeds, torch.zeros_like(r.token_embeds))


def test_permuting_real_embeddings_changes_logits_but_zeroed_emb_off_logits_are_permutation_invariant():
    # Directly validates the embedding gate is NOT a no-op: a policy fed the
    # REAL (permuted) embeddings produces DIFFERENT logits under a
    # permutation, but the same policy fed the zeroed emb_off substitute
    # (as `run_local_adaptive_episode` constructs it) is invariant to how
    # the (discarded) real embeddings would have been ordered -- scalars
    # held fixed throughout.
    token_embed_dim = 6
    num_scalar_features = 15
    n = 5
    policy = _make_policy(token_embed_dim, num_scalar_features)
    # BudgetMaskPolicy.head is zero-initialized by design (the fresh policy
    # must match the budget-aware prior exactly, a SCALAR broadcast
    # constant across positions) -- so an untrained policy's logits are
    # trivially input-independent and this test's premise ("real embeddings
    # make the logits input-order-sensitive") would be vacuously true for
    # the wrong reason. Give the head nonzero weights so it actually reads
    # its input, matching any policy partway through training.
    torch.manual_seed(99)
    with torch.no_grad():
        policy.head.weight.normal_()
        policy.head.bias.normal_()
    g = torch.Generator().manual_seed(7)
    scalars = torch.rand(n, num_scalar_features, generator=g)
    real_embeds = torch.rand(n, token_embed_dim, generator=g)
    perm = torch.randperm(n, generator=g)

    logits_real = policy.compute_adaptive_logits(real_embeds, scalars, b=3, H=4, A=10, n=n)
    logits_real_permuted = policy.compute_adaptive_logits(real_embeds[perm], scalars, b=3, H=4, A=10, n=n)
    assert not torch.allclose(logits_real, logits_real_permuted)

    zeroed = torch.zeros_like(real_embeds)  # what embedding_enabled=False substitutes, regardless of real_embeds content/order
    zeroed_permuted_input = torch.zeros_like(real_embeds[perm])  # permuting BEFORE zeroing is still all-zero
    logits_off = policy.compute_adaptive_logits(zeroed, scalars, b=3, H=4, A=10, n=n)
    logits_off_permuted = policy.compute_adaptive_logits(zeroed_permuted_input, scalars, b=3, H=4, A=10, n=n)
    assert torch.allclose(logits_off, logits_off_permuted)


# --- GRPO replay logprob consistency --------------------------------------


def test_replay_logprob_matches_rollout_on_discretionary_rounds():
    model = make_tiny_setflow(seed=40)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    policy = _make_policy(token_embed_dim, NUM_SCALAR_FEATURES_EXTENDED)

    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None, _policy=policy):
        return _policy.sample_adaptive_action(
            scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions,
        )

    for embedding_enabled in (True, False):
        trace = run_local_adaptive_episode(
            model, H=4, W=4, action_fn=action_fn, num_flow_steps=16, device="cpu",
            generator_seed=41, mask_seed=42, use_extended_scalars=True, embedding_enabled=embedding_enabled,
        )
        discretionary = [r for r in trace.rounds if not r.is_deterministic]
        assert len(discretionary) > 0
        for r in discretionary:
            replayed = policy.adaptive_log_prob(
                r.scalars, r.token_embeds, r.mask, r.b_before, r.H, r.A_before, r.r, r.n,
            )
            assert torch.allclose(replayed, r.old_logprob, atol=1e-5), (embedding_enabled, replayed, r.old_logprob)
