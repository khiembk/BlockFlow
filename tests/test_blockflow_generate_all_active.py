"""Correctness checks for Stage-1 generation's `flow_scope` contract (spec
Algorithm 2 vs. this repo's prior one-block generation cap -- see
docs/blockflow_old_code_root_cause_audit.md, finding #1).

Small, direct, CPU-only checks against a tiny deterministic backbone, in the
same style as `tests/test_blockflow.py`.
"""

import torch

from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB_SIZE = 20
SOURCE_LEN = 3
COMMIT_SIZE = 4
TARGET_BLOCKS = 3
MAX_NEW_TOKENS = COMMIT_SIZE * TARGET_BLOCKS  # 12: exactly 3 full blocks, no remainder


def _make_model(flow_scope: str, seed: int = 0) -> AdaptiveBlockFlow:
    torch.manual_seed(seed)
    length = SOURCE_LEN + MAX_NEW_TOKENS
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": length,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": 16,
        "cond_dim": 16,
        "n_heads": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": VOCAB_SIZE,
        "block_size": COMMIT_SIZE,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
    }
    tokenization_config = {
        "vocab_size": VOCAB_SIZE,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        # No EOS token in this vocab range used by sampled ids, and sampling
        # is greedy (do_sample=False) against an untrained (zero-init output
        # layer -> near-uniform logits) backbone -- but to make the "no EOS"
        # precondition airtight regardless of backbone output, disable EOS
        # checking entirely for these tests.
        "eos_token_id": None,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=length,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        flow_scope=flow_scope,
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    model.eval()
    return model


def _generate_with_active_counts(model: AdaptiveBlockFlow, source: torch.LongTensor):
    """Runs `generate` while recording each round's active-span size, by
    wrapping `_solve_flow_round` (the one shared implementation `generate`
    and `rollout_for_grpo` both call) rather than reimplementing the round
    loop here."""
    active_counts: list[int] = []
    history: list = []
    original = model._solve_flow_round

    def _wrapped(*args, **kwargs):
        p_theta, active_mask, hidden_state, nfe = original(*args, **kwargs)
        active_counts.append(int(active_mask.sum().item()))
        return p_theta, active_mask, hidden_state, nfe

    model._solve_flow_round = _wrapped
    try:
        output = model.generate(
            inputs=source,
            max_new_tokens=MAX_NEW_TOKENS,
            num_flow_steps=2,
            do_sample=False,
            return_dict_in_generate=True,
            history=history,
        )
    finally:
        model._solve_flow_round = original
    return output, active_counts, history


def test_all_remaining_solves_full_active_span_each_round():
    """flow_scope='all_remaining': round k's active span is every remaining
    target position (12, 8, 4 for 3 blocks of 4), not just the next block."""
    model = _make_model(flow_scope="all_remaining")
    source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
    output, active_counts, _ = _generate_with_active_counts(model, source)

    assert active_counts == [12, 8, 4]
    assert output.num_rounds == 3
    # NFE is num_flow_steps per round regardless of active-span width (the
    # spec's point: NFE is unchanged by flow_scope, but FLOPs/VRAM are not).
    assert output.nfe == 2 * 3


def test_next_block_only_solves_one_block_each_round():
    """flow_scope='next_block_only' (legacy): round k's active span is capped
    at exactly `commit_size`, matching this repo's original behavior."""
    model = _make_model(flow_scope="next_block_only")
    source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
    output, active_counts, _ = _generate_with_active_counts(model, source)

    assert active_counts == [4, 4, 4]
    assert output.num_rounds == 3
    assert output.nfe == 2 * 3


def test_exactly_commit_size_new_tokens_committed_each_round():
    """Regardless of flow_scope, exactly `commit_size` NEW positions are
    committed per (nonfinal) round -- all_remaining's wider active span only
    changes what's *solved*, never what's *committed*."""
    for flow_scope in ("all_remaining", "next_block_only"):
        model = _make_model(flow_scope=flow_scope)
        source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
        _, _, history = _generate_with_active_counts(model, source)

        assert len(history) == TARGET_BLOCKS
        for commit_positions, _snapshot in history:
            assert commit_positions.numel() == COMMIT_SIZE


def test_commit_immutability_holds_under_all_remaining():
    """Previously committed tokens are bit-identical after every later round,
    even though later rounds re-solve (with freshly drawn noise) over a
    changing, wider active span -- the spec's 'discard and redraw' contract."""
    model = _make_model(flow_scope="all_remaining")
    source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
    _, _, history = _generate_with_active_counts(model, source)

    for i, (commit_positions_i, snapshot_i) in enumerate(history):
        for _commit_positions_j, snapshot_j in history[i:]:
            assert torch.equal(
                snapshot_j[0, commit_positions_i], snapshot_i[0, commit_positions_i]
            )


def test_all_remaining_resolves_with_fresh_noise_each_round():
    """Each round's flow solve starts from freshly drawn Gaussian noise (not a
    carried-over state from the previous round's discarded future candidates)
    -- `_solve_flow_round` always samples `z = torch.randn(...)` at its own
    start, so repeated rounds over the same (still-active) canvas positions
    are not deterministic copies of each other even with a fixed seed at the
    top-level call."""
    model = _make_model(flow_scope="all_remaining")
    source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))

    seen_z: list[torch.Tensor] = []
    original_randn = torch.randn

    def _spy_randn(*args, **kwargs):
        z = original_randn(*args, **kwargs)
        if len(args) >= 1 and args[-1] == VOCAB_SIZE:
            seen_z.append(z.clone())
        return z

    torch.manual_seed(0)
    torch.randn = _spy_randn
    try:
        model.generate(
            inputs=source,
            max_new_tokens=MAX_NEW_TOKENS,
            num_flow_steps=2,
            do_sample=False,
        )
    finally:
        torch.randn = original_randn

    assert len(seen_z) == TARGET_BLOCKS  # one fresh z per round
    # Rounds 1 and 2 both still include the shrinking-but-shared tail of
    # positions; their freshly drawn noise at those shared positions differs.
    shared_len = min(z.shape[1] for z in seen_z[1:])
    assert not torch.allclose(seen_z[1][:, :shared_len], seen_z[2][:, :shared_len])
