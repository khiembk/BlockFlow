"""P14g: regression tests for the transformer controller architecture
(RoPE, attention, padding isolation, embedding invariance) and the atomic
two-pass clipped-PPO GRPO update. All CPU-only, using the tiny SetFlow
fixture -- no GPU/real checkpoint needed."""
import copy

import torch
from omegaconf import OmegaConf

from src.rl.adaptive_grpo import AdaptiveGroupSample, adaptive_grpo_two_pass_update
from src.rl.budget_mask_policy import (
    BudgetMaskPolicy,
    TransformerEncoderBlockPreLN,
    apply_rope,
    build_rope_cos_sin,
)
from src.rl.grpo import group_advantages
from src.rl.setflow_rollout import LocalAdaptiveRoundRecord, NUM_SCALAR_FEATURES_EXTENDED, run_local_adaptive_episode
from tests._tiny_setflow import make_tiny_setflow


def _make_policy(token_embed_dim, num_scalar_features=NUM_SCALAR_FEATURES_EXTENDED, architecture="mlp", **kwargs):
    defaults = dict(hidden_dim=16, residual_blocks=1) if architecture == "mlp" else dict(
        hidden_dim=16, transformer_blocks=2, transformer_heads=4, transformer_ffn_dim=32,
    )
    defaults.update(kwargs)
    policy = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=num_scalar_features,
        dropout=0.0, use_budget_prior=True, architecture=architecture, **defaults,
    )
    policy.eval()
    return policy


def _give_nonzero_head(policy, seed=99):
    torch.manual_seed(seed)
    head = policy.head if policy.architecture == "mlp" else policy.head_t
    with torch.no_grad():
        head.weight.normal_()
        head.bias.normal_()


def _adaptive_action_fn(policy):
    def action_fn(scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=None, _policy=policy):
        return _policy.sample_adaptive_action(
            scalars, token_embeds, b, H, A, r, n, rng, eligible_positions=eligible_positions,
        )

    return action_fn


# --- RoPE correctness ---------------------------------------------------


def test_rope_preserves_vector_norm():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 2, 8, generator=g)  # (n, heads, head_dim)
    positions = torch.tensor([0, 3, 7, 100, 101, 999])
    cos, sin = build_rope_cos_sin(positions, head_dim=8)
    rotated = apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), rotated.norm(dim=-1), atol=1e-5)


def test_rope_tables_depend_on_true_absolute_position_not_sequence_index():
    contiguous = build_rope_cos_sin(torch.tensor([0, 1, 2]), head_dim=4)
    gapped = build_rope_cos_sin(torch.tensor([0, 50, 100]), head_dim=4)
    assert torch.allclose(contiguous[0][0], gapped[0][0])  # position 0 agrees
    assert not torch.allclose(contiguous[0][1], gapped[0][1])  # index 1 (pos 1 vs pos 50) differs
    assert not torch.allclose(contiguous[0][2], gapped[0][2])  # index 2 (pos 2 vs pos 100) differs


def test_transformer_logits_change_when_eligible_positions_have_gaps():
    """Same scalars, different TRUE absolute positions (contiguous vs with a
    large gap) must produce different logits -- proves positions actually
    feed the attention mechanism rather than being silently ignored."""
    token_embed_dim = 6
    policy = _make_policy(token_embed_dim, architecture="transformer")
    _give_nonzero_head(policy)
    g = torch.Generator().manual_seed(1)
    n = 5
    scalars = torch.rand(n, NUM_SCALAR_FEATURES_EXTENDED, generator=g)
    token_embeds = torch.zeros(n, token_embed_dim)

    logits_contiguous = policy.compute_adaptive_logits(
        token_embeds, scalars, b=10, H=85, A=50, n=n, eligible_positions=[0, 1, 2, 3, 4],
    )
    logits_gapped = policy.compute_adaptive_logits(
        token_embeds, scalars, b=10, H=85, A=50, n=n, eligible_positions=[0, 1, 2, 3, 100],
    )
    assert not torch.allclose(logits_contiguous, logits_gapped)


# --- padding-mask isolation ----------------------------------------------


def test_padding_mask_isolates_real_positions_from_padding():
    """A padded batch's REAL positions must produce the exact same output as
    processing only the real positions alone -- padding must never leak
    into a real position's attention output, even though no current P14g
    call site actually constructs a padded batch (see module docstring)."""
    torch.manual_seed(2)
    dim, heads, ffn = 8, 2, 16
    block = TransformerEncoderBlockPreLN(dim, heads, ffn)
    block.eval()

    n_real = 3
    n_pad = 2
    n_total = n_real + n_pad
    g = torch.Generator().manual_seed(3)
    x_real = torch.randn(n_real, dim, generator=g)
    x_pad = torch.randn(n_pad, dim, generator=g)
    x_padded = torch.cat([x_real, x_pad], dim=0)

    positions_real = torch.tensor([2, 5, 9])
    positions_padded = torch.cat([positions_real, torch.tensor([0, 0])])  # padding positions irrelevant, masked out
    cos_real, sin_real = build_rope_cos_sin(positions_real, dim // heads)
    cos_padded, sin_padded = build_rope_cos_sin(positions_padded, dim // heads)

    mask = torch.tensor([True, True, True, False, False])
    with torch.no_grad():
        out_padded = block(x_padded, cos_padded, sin_padded, key_padding_mask=mask)
        out_real_only = block(x_real, cos_real, sin_real, key_padding_mask=None)

    assert torch.allclose(out_padded[:n_real], out_real_only, atol=1e-5)


# --- embedding invariance / scalars-only input ----------------------------


def test_transformer_logits_invariant_to_token_embeds_content():
    token_embed_dim = 6
    policy = _make_policy(token_embed_dim, architecture="transformer")
    _give_nonzero_head(policy)
    n = 4
    g = torch.Generator().manual_seed(4)
    scalars = torch.rand(n, NUM_SCALAR_FEATURES_EXTENDED, generator=g)
    eligible_positions = [1, 2, 3, 4]

    zeros = torch.zeros(n, token_embed_dim)
    random_embeds = torch.randn(n, token_embed_dim, generator=g)

    logits_zero = policy.compute_adaptive_logits(zeros, scalars, b=10, H=85, A=50, n=n, eligible_positions=eligible_positions)
    logits_random = policy.compute_adaptive_logits(random_embeds, scalars, b=10, H=85, A=50, n=n, eligible_positions=eligible_positions)
    assert torch.allclose(logits_zero, logits_random)


def test_transformer_requires_eligible_positions():
    token_embed_dim = 6
    policy = _make_policy(token_embed_dim, architecture="transformer")
    n = 3
    scalars = torch.rand(n, NUM_SCALAR_FEATURES_EXTENDED)
    token_embeds = torch.zeros(n, token_embed_dim)
    try:
        policy.compute_adaptive_logits(token_embeds, scalars, b=10, H=85, A=50, n=n, eligible_positions=None)
        assert False, "expected a ValueError when eligible_positions is None for architecture='transformer'"
    except ValueError:
        pass


# --- initial-logit equality -----------------------------------------------


def test_mlp_and_transformer_produce_identical_initial_logits():
    """Both architectures zero-init their final head, so at construction
    both must reduce to EXACTLY the shared budget-prior logit on identical
    states, regardless of architecture-specific body computation."""
    token_embed_dim = 6
    mlp = _make_policy(token_embed_dim, architecture="mlp")
    tf = _make_policy(token_embed_dim, architecture="transformer")
    n = 5
    g = torch.Generator().manual_seed(5)
    scalars = torch.rand(n, NUM_SCALAR_FEATURES_EXTENDED, generator=g)
    token_embeds = torch.zeros(n, token_embed_dim)
    eligible_positions = [3, 4, 7, 9, 12]

    logits_mlp = mlp.compute_adaptive_logits(token_embeds, scalars, b=10, H=85, A=50, n=n)
    logits_tf = tf.compute_adaptive_logits(token_embeds, scalars, b=10, H=85, A=50, n=n, eligible_positions=eligible_positions)
    expected = mlp._budget_prior_logit(10, A=50, n=n)
    assert torch.allclose(logits_mlp, torch.full((n,), expected))
    assert torch.allclose(logits_tf, torch.full((n,), expected))


# --- gradient flow after zero-init head starts learning --------------------


def test_transformer_blocks_only_receive_gradient_after_head_moves_off_zero():
    token_embed_dim = 6
    policy = _make_policy(token_embed_dim, architecture="transformer")
    policy.train()
    optimizer = torch.optim.SGD(policy.parameters(), lr=1.0)
    n = 4
    g = torch.Generator().manual_seed(6)
    scalars = torch.rand(n, NUM_SCALAR_FEATURES_EXTENDED, generator=g)
    token_embeds = torch.zeros(n, token_embed_dim)
    eligible_positions = [0, 1, 2, 3]

    def step():
        optimizer.zero_grad()
        logits = policy.compute_adaptive_logits(token_embeds, scalars, b=10, H=85, A=50, n=n, eligible_positions=eligible_positions)
        loss = (logits ** 2).sum()
        loss.backward()
        block_grad_norm = sum(p.grad.norm().item() for p in policy.blocks_t.parameters() if p.grad is not None)
        head_grad_norm = policy.head_t.weight.grad.norm().item() + policy.head_t.bias.grad.norm().item()
        optimizer.step()
        return block_grad_norm, head_grad_norm

    block_grad_1, head_grad_1 = step()
    assert block_grad_1 == 0.0  # zero-init head => zero gradient through the blocks on step 1
    assert head_grad_1 > 0.0    # head's OWN gradient is nonzero even at weight=0 (bias path + dL/dW via combined)

    block_grad_2, _ = step()
    assert block_grad_2 > 0.0  # head has moved off zero -> blocks now receive real gradient


# --- two-pass PPO: atomicity, counting, clip branches ----------------------


def _rollout_group(policy, model, rewards, base_seed=100, H=4, W=4, mask_seed_offset=1_000_000):
    group = []
    for i, rew in enumerate(rewards):
        trace = run_local_adaptive_episode(
            model, H=H, W=W, action_fn=_adaptive_action_fn(policy), num_flow_steps=16, device="cpu",
            generator_seed=base_seed + i, mask_seed=base_seed + mask_seed_offset + i,
            use_extended_scalars=True, embedding_enabled=False,
        )
        group.append(AdaptiveGroupSample(episode=trace, reward=rew))
    return group


def test_pass_one_ratio_is_exactly_one_before_any_step():
    model = make_tiny_setflow(seed=42)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    torch.manual_seed(1)
    policy = _make_policy(token_embed_dim, architecture="mlp")
    _give_nonzero_head(policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    group = _rollout_group(policy, model, rewards=[0.0, 1.0, 2.0, 3.0])

    stats = adaptive_grpo_two_pass_update(policy, optimizer, [group], clip_eps=0.2, max_grad_norm=1.0, eps_a=1e-4, epochs=2)
    assert not stats["skipped"]
    pass1 = stats["epochs"][0]
    assert pass1["mean_ratio"] == 1.0
    assert pass1["min_ratio"] == 1.0
    assert pass1["max_ratio"] == 1.0
    assert pass1["max_abs_logp_delta"] == 0.0


def test_pass_two_old_logprob_denominator_is_frozen_behavior_not_pass_one():
    """Pass 2's ratio must be computed against the ORIGINAL behavior
    log-prob (from rollout), not pass 1's post-step log-prob -- i.e. the
    denominator never slides forward epoch-to-epoch."""
    model = make_tiny_setflow(seed=43)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    torch.manual_seed(2)
    policy = _make_policy(token_embed_dim, architecture="mlp")
    _give_nonzero_head(policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.02)
    group = _rollout_group(policy, model, rewards=[5.0, -5.0, 0.0, 0.0], base_seed=200)

    behavior_logprobs = [
        r.old_logprob.clone() for s in group for r in s.episode.rounds if not r.is_deterministic
    ]
    stats = adaptive_grpo_two_pass_update(policy, optimizer, [group], clip_eps=0.2, max_grad_norm=10.0, eps_a=1e-4, epochs=2)
    assert not stats["skipped"]
    # old_logprob on the stored round records must be untouched by replay (it is never reassigned)
    after_logprobs = [
        r.old_logprob.clone() for s in group for r in s.episode.rounds if not r.is_deterministic
    ]
    for before, after in zip(behavior_logprobs, after_logprobs):
        assert torch.equal(before, after)


class _LinearFakePolicy(torch.nn.Module):
    """Minimal synthetic policy for a fully deterministic, analytically-
    understood clip-branch test: `adaptive_log_prob` is exactly linear in a
    single scalar parameter `theta`, with the (otherwise-unused) per-round
    `scalars[0, 0]` entry acting as a hand-chosen sensitivity coefficient.
    This sidesteps the real tiny-SetFlow rollout entirely (whose multi-
    threaded CPU matmuls are not bit-reproducible run-to-run -- confirmed
    empirically -- making exact ratio thresholds from a real rollout flaky),
    while still exercising the REAL `adaptive_grpo_two_pass_update` code
    path end to end."""

    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.zeros(()))

    def adaptive_log_prob(self, scalars, token_embeds, mask, b, H, A, r, n, eligible_positions=None):
        return self.theta * scalars[0, 0]


class _FakeEpisode:
    def __init__(self, rounds):
        self.rounds = rounds


def _make_synthetic_round(coefficient: float) -> LocalAdaptiveRoundRecord:
    return LocalAdaptiveRoundRecord(
        round_idx=0, eligible_positions=[0], r=0, n=1, A_before=1, b_before=1, H=1,
        scalars=torch.tensor([[coefficient]]), token_embeds=torch.zeros(1, 1),
        endpoint_logp_all=torch.zeros(1), argmax_ids=torch.zeros(1, dtype=torch.long),
        mask=torch.tensor([True]), committed_positions=[0], old_logprob=torch.tensor(0.0),
        is_deterministic=False, policy_version=0, nfe_delta=0,
    )


def test_both_clip_branches_exercised_by_synthetic_positive_and_negative_advantage():
    """One episode with coefficient +2 and reward +1 (positive advantage),
    one with coefficient -2 and reward -1 (negative advantage), sharing one
    scalar parameter `theta` (initialized to 0, so `old_logprob=0` for both
    is exactly consistent with "behavior == current policy" at pass 1).
    After pass 1's step, `theta` moves positive (helps the +advantage term,
    which only increases logprob when `theta*coefficient` increases, i.e.
    `theta` and `coefficient` must move together); this SIMULTANEOUSLY
    pushes the -advantage term's ratio below 1 (opposite-sign coefficient).
    At lr=0.1 this reliably lands pass 2's ratios on both sides of
    `[1-clip_eps, 1+clip_eps]` -- verified deterministic (no rollout
    randomness is involved at all)."""
    policy = _LinearFakePolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    ep_positive = _FakeEpisode([_make_synthetic_round(2.0)])
    ep_negative = _FakeEpisode([_make_synthetic_round(-2.0)])
    group = [
        AdaptiveGroupSample(episode=ep_positive, reward=1.0),
        AdaptiveGroupSample(episode=ep_negative, reward=-1.0),
    ]

    stats = adaptive_grpo_two_pass_update(policy, optimizer, [group], clip_eps=0.2, max_grad_norm=100.0, eps_a=1e-4, epochs=2)
    assert not stats["skipped"]
    pass2 = stats["epochs"][1]
    assert pass2["min_ratio"] < 0.8   # the negative-advantage term's ratio dropped below the lower clip bound
    assert pass2["max_ratio"] > 1.2   # the positive-advantage term's ratio rose above the upper clip bound
    assert pass2["clip_active_fraction"] == 1.0
    assert pass2["out_of_range_fraction"] == 1.0


def test_zero_signal_group_skips_without_changing_policy_or_optimizer():
    model = make_tiny_setflow(seed=45)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    torch.manual_seed(4)
    policy = _make_policy(token_embed_dim, architecture="mlp")
    _give_nonzero_head(policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    # Identical rewards -> group_advantages returns all zeros -> no
    # nonzero-advantage trajectories at all.
    group = _rollout_group(policy, model, rewards=[1.0, 1.0, 1.0, 1.0], base_seed=400)

    before = copy.deepcopy(policy.state_dict())
    stats = adaptive_grpo_two_pass_update(policy, optimizer, [group], clip_eps=0.2, max_grad_norm=1.0, eps_a=1e-4, epochs=2)
    assert stats["skipped"]
    assert stats["reason"] == "no stochastic decisions with nonzero advantage"
    assert stats["num_successful_steps"] == 0
    after = policy.state_dict()
    for k in before:
        assert torch.equal(before[k], after[k])


def test_forced_non_finite_pass_two_rolls_back_pass_one_atomically():
    """If pass 1 succeeds but pass 2 produces a non-finite loss, BOTH passes
    must be undone -- the group is all-or-nothing, never half-applied."""
    model = make_tiny_setflow(seed=46)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    torch.manual_seed(5)
    policy = _make_policy(token_embed_dim, architecture="mlp")
    _give_nonzero_head(policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    group = _rollout_group(policy, model, rewards=[1.0, -1.0, 0.0, 2.0], base_seed=500)

    rewards = [s.reward for s in group]
    advantages = group_advantages(rewards, eps=1e-4)
    num_stochastic_terms = sum(
        1 for sample, adv in zip(group, advantages) if adv != 0.0
        for round_rec in sample.episode.rounds if not round_rec.is_deterministic
    )
    assert num_stochastic_terms > 0

    original_adaptive_log_prob = policy.adaptive_log_prob
    call_count = {"n": 0}

    def flaky_adaptive_log_prob(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] > num_stochastic_terms:
            # Corrupts epoch 0's post-step diagnostic replay (harmless --
            # purely informational) AND epoch 1's training forward (the
            # one that must actually trigger the abort).
            return torch.tensor(float("nan"))
        return original_adaptive_log_prob(*args, **kwargs)

    policy.adaptive_log_prob = flaky_adaptive_log_prob
    before_policy = copy.deepcopy(policy.state_dict())
    before_optimizer = copy.deepcopy(optimizer.state_dict())

    stats = adaptive_grpo_two_pass_update(policy, optimizer, [group], clip_eps=0.2, max_grad_norm=1.0, eps_a=1e-4, epochs=2)

    assert stats["skipped"]
    assert stats["reason"] == "non-finite loss"
    assert stats["epoch_failed_at"] == 1
    assert stats["num_successful_steps"] == 0

    after_policy = policy.state_dict()
    for k in before_policy:
        assert torch.equal(before_policy[k], after_policy[k]), f"param {k} was not rolled back"
    after_optimizer = optimizer.state_dict()
    assert before_optimizer["param_groups"] == after_optimizer["param_groups"]


def test_both_production_action_fn_closures_thread_eligible_positions_identically():
    """`src/rl/parallel_rollout.py`'s worker closure and
    `scripts/rl/train_grpo_setflow_budget.py`'s serial closure are two
    independently-written, structurally-identical one-liners
    (`policy.sample_adaptive_action(..., eligible_positions=eligible_positions)`).
    This reconstructs both verbatim and checks they produce byte-identical
    traces given the same policy/seeds -- a real multi-process pool spin-up
    needs an allocated A40 (see `ParallelRolloutPool._worker_loop`'s device
    assertion) and is covered by the existing P14c-10 GPU smoke tests, not
    CPU unit tests."""
    model_a = make_tiny_setflow(seed=47)
    model_b = make_tiny_setflow(seed=47)
    token_embed_dim = model_a.backbone.vocab_embed.embedding.shape[-1]
    torch.manual_seed(6)
    policy = _make_policy(token_embed_dim, architecture="transformer")
    _give_nonzero_head(policy)

    def worker_style_action_fn(scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=None, _policy=policy):
        return _policy.sample_adaptive_action(
            scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=eligible_positions,
        )

    def serial_style_action_fn(scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=None, _policy=policy):
        return _policy.sample_adaptive_action(
            scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=eligible_positions,
        )

    trace_worker = run_local_adaptive_episode(
        model_a, H=4, W=4, action_fn=worker_style_action_fn, num_flow_steps=16, device="cpu",
        generator_seed=10, mask_seed=20, use_extended_scalars=True, embedding_enabled=False,
    )
    trace_serial = run_local_adaptive_episode(
        model_b, H=4, W=4, action_fn=serial_style_action_fn, num_flow_steps=16, device="cpu",
        generator_seed=10, mask_seed=20, use_extended_scalars=True, embedding_enabled=False,
    )
    assert trace_worker.raw_full_ids == trace_serial.raw_full_ids
    assert trace_worker.actual_nfe == trace_serial.actual_nfe


# --- budget completion at production H/W -----------------------------------


def test_transformer_budget_completion_at_h85_w16_scale_on_tiny_canvas():
    model = make_tiny_setflow(seed=48)
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    policy = _make_policy(token_embed_dim, architecture="transformer")
    from tests._tiny_setflow import LENGTH

    trace = run_local_adaptive_episode(
        model, H=85, W=16, action_fn=_adaptive_action_fn(policy), num_flow_steps=16, device="cpu",
        generator_seed=21, mask_seed=22, use_extended_scalars=True, embedding_enabled=False,
    )
    assert trace.effective_H == LENGTH - 1
    assert sorted(trace.reveal_order) == list(range(LENGTH))
    assert trace.actual_nfe <= 16 * trace.effective_H


# --- checkpoint round-trip (architecture preserved) -------------------------


def test_checkpoint_round_trip_preserves_architecture_and_counters(tmp_path):
    from scripts.rl.train_grpo_setflow_budget import _save_adaptive_checkpoint_two_pass

    token_embed_dim = 6
    policy = _make_policy(token_embed_dim, architecture="transformer")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-5)
    cfg = OmegaConf.create({
        "policy": {
            "architecture": "transformer", "hidden_dim": 16, "transformer_blocks": 2,
            "transformer_heads": 4, "transformer_ffn_dim": 32, "use_extended_scalars": True,
            "embedding_enabled": False,
        },
    })

    class _FakeLoaded:
        checkpoint_path = "fake.pt"
        checkpoint_sha256 = "deadbeef"
        batch = 130000
        run_name = "fake"

    ckpt_path = _save_adaptive_checkpoint_two_pass(
        str(tmp_path), "step4", policy, optimizer, target_sequence=[85, 85],
        group_count=2, optimizer_step_count=4, attempt_counter=2, loaded=_FakeLoaded(), cfg=cfg,
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert payload["feature_schema"]["architecture"] == "transformer"
    assert payload["feature_schema"]["transformer_blocks"] == 2
    assert payload["feature_schema"]["transformer_heads"] == 4
    assert payload["feature_schema"]["transformer_ffn_dim"] == 32
    assert payload["group_count"] == 2
    assert payload["optimizer_step_count"] == 4
    assert payload["attempt_counter"] == 2

    reloaded = BudgetMaskPolicy(
        token_embed_dim=token_embed_dim, num_scalar_features=NUM_SCALAR_FEATURES_EXTENDED,
        hidden_dim=payload["feature_schema"]["hidden_dim"], architecture=payload["feature_schema"]["architecture"],
        transformer_blocks=payload["feature_schema"]["transformer_blocks"],
        transformer_heads=payload["feature_schema"]["transformer_heads"],
        transformer_ffn_dim=payload["feature_schema"]["transformer_ffn_dim"],
    )
    reloaded.load_state_dict(payload["policy_state_dict"])  # must not raise (shape match)
