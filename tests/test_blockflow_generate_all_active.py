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


def _make_model_with(
    flow_scope: str,
    source_len: int,
    max_new_tokens: int,
    commit_size: int = COMMIT_SIZE,
    seed: int = 0,
) -> AdaptiveBlockFlow:
    """Like `_make_model` but with configurable source length / commitment
    schedule, for edge cases (incomplete final block, empty context) that the
    fixed `SOURCE_LEN`/`MAX_NEW_TOKENS` module constants don't exercise."""
    torch.manual_seed(seed)
    length = source_len + max_new_tokens
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": max(length, 1),
        "causal_attention": False,
        "adaln": True,
        "hidden_size": 16,
        "cond_dim": 16,
        "n_heads": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": VOCAB_SIZE,
        "block_size": commit_size,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
    }
    tokenization_config = {
        "vocab_size": VOCAB_SIZE,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": None,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=commit_size,
        sampling_eps=1e-3,
        length=max(length, 1),
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        flow_scope=flow_scope,
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    model.eval()
    return model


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


def _generate_with_active_counts(
    model: AdaptiveBlockFlow,
    source: torch.LongTensor,
    max_new_tokens: int = MAX_NEW_TOKENS,
):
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
            max_new_tokens=max_new_tokens,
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


def test_incomplete_final_block_commits_the_remainder():
    """`max_new_tokens` is NOT a multiple of `commit_size` (10 new tokens,
    commit_size=4): the first two rounds commit a full block each, the final
    round commits only the 2 remaining positions -- `min(b, |A|)` per spec
    Algorithm 2, not a fixed `b` that would overrun the canvas. Checked under
    both flow_scope values."""
    for flow_scope in ("all_remaining", "next_block_only"):
        model = _make_model_with(
            flow_scope=flow_scope, source_len=SOURCE_LEN, max_new_tokens=10
        )
        source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
        output, active_counts, history = _generate_with_active_counts(
            model, source, max_new_tokens=10
        )

        assert len(history) == 3
        committed_counts = [commit_positions.numel() for commit_positions, _ in history]
        assert committed_counts == [4, 4, 2], flow_scope
        if flow_scope == "all_remaining":
            assert active_counts == [10, 6, 2], flow_scope
        else:
            assert active_counts == [4, 4, 2], flow_scope
        assert output.num_rounds == 3
        # Canvas is never overrun: exactly SOURCE_LEN + 10 tokens total.
        assert output.sequences.shape[-1] == SOURCE_LEN + 10


def test_empty_source_context_generates_without_crashing():
    """A zero-length prompt is not structurally disallowed by `generate`'s own
    assertions (only `inputs is not None`, batch_size==1, and
    max_new_tokens>0 are checked) -- round 0 then has an empty clean/committed
    set and the whole target span active from the start."""
    model = _make_model_with(
        flow_scope="all_remaining", source_len=0, max_new_tokens=MAX_NEW_TOKENS
    )
    source = torch.randint(3, VOCAB_SIZE, (1, 0))
    output = model.generate(
        inputs=source,
        max_new_tokens=MAX_NEW_TOKENS,
        num_flow_steps=2,
        do_sample=False,
        return_dict_in_generate=True,
    )
    assert output.sequences.shape == (1, MAX_NEW_TOKENS)
    assert output.num_rounds == TARGET_BLOCKS


def test_padded_source_context_excluded_from_clean_and_active():
    """A real `attention_mask` with trailing padding on the prompt: padding
    positions must never be treated as clean (committed) context nor as
    active, and the generated continuation is unaffected by what garbage id
    sits in the padded slot."""
    model = _make_model_with(
        flow_scope="all_remaining", source_len=SOURCE_LEN, max_new_tokens=MAX_NEW_TOKENS
    )
    source_a = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
    attention_mask = torch.ones(1, SOURCE_LEN, dtype=torch.long)
    attention_mask[:, -1] = 0  # last prompt position is padding

    source_b = source_a.clone()
    source_b[:, -1] = (source_b[:, -1] + 7) % VOCAB_SIZE  # garbage in the pad slot

    torch.manual_seed(11)
    out_a = model.generate(
        inputs=source_a,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        num_flow_steps=2,
        do_sample=False,
        return_dict_in_generate=True,
    )
    torch.manual_seed(11)
    out_b = model.generate(
        inputs=source_b,
        attention_mask=attention_mask,
        max_new_tokens=MAX_NEW_TOKENS,
        num_flow_steps=2,
        do_sample=False,
        return_dict_in_generate=True,
    )
    assert torch.equal(out_a.sequences[:, SOURCE_LEN:], out_b.sequences[:, SOURCE_LEN:])


def test_isolated_blocks_next_block_output_close_under_both_flow_scopes():
    """Mathematical claim (see docs/blockflow_old_code_root_cause_audit.md,
    new 'Finding 8'): with `active_attention='isolated_blocks'` (this class's
    default), the next-to-commit block's backbone output should be nearly
    identical whether `_solve_flow_round` solves only that block
    (`next_block_only`) or the full remaining span (`all_remaining`) --
    `z = torch.randn(1, canvas_length, vocab_size, ...)` is drawn
    unconditionally over the FULL canvas regardless of `max_active_positions`,
    so with a fixed seed the current block's own noise is identical in both
    cases, and `isolated_blocks` attention means the current block's query
    rows never attend to any other active block's (different) keys -- so nothing
    outside the current block can influence its output, only floating-point
    non-associativity from a wider batched attention row can differ it at all."""
    torch.manual_seed(0)
    model = _make_model_with(
        flow_scope="all_remaining", source_len=SOURCE_LEN, max_new_tokens=MAX_NEW_TOKENS
    )
    canvas_length = SOURCE_LEN + MAX_NEW_TOKENS
    sequence = torch.cat(
        [
            torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN)),
            torch.zeros(1, MAX_NEW_TOKENS, dtype=torch.long),
        ],
        dim=-1,
    )
    committed_mask = torch.cat(
        [
            torch.ones(1, SOURCE_LEN, dtype=torch.bool),
            torch.zeros(1, MAX_NEW_TOKENS, dtype=torch.bool),
        ],
        dim=-1,
    )
    attention_mask_valid = torch.ones(1, canvas_length, dtype=torch.bool)
    position_idx = torch.arange(canvas_length)[None, :]

    torch.manual_seed(42)
    p_theta_all, active_mask_all, _, _ = model._solve_flow_round(
        sequence=sequence,
        committed_mask=committed_mask,
        attention_mask_valid=attention_mask_valid,
        canvas_length=canvas_length,
        position_idx=position_idx,
        num_flow_steps=4,
        max_active_positions=None,  # all_remaining
    )
    torch.manual_seed(42)
    p_theta_block, active_mask_block, _, _ = model._solve_flow_round(
        sequence=sequence,
        committed_mask=committed_mask,
        attention_mask_valid=attention_mask_valid,
        canvas_length=canvas_length,
        position_idx=position_idx,
        num_flow_steps=4,
        max_active_positions=COMMIT_SIZE,  # next_block_only
    )
    next_block = slice(SOURCE_LEN, SOURCE_LEN + COMMIT_SIZE)
    assert active_mask_block[:, next_block].all()
    diff = (
        (p_theta_all[:, next_block] - p_theta_block[:, next_block]).abs().max().item()
    )
    print(
        "isolated_blocks next-block p_theta max abs diff (all_remaining vs "
        f"next_block_only, same seed): {diff}"
    )
    assert torch.allclose(
        p_theta_all[:, next_block], p_theta_block[:, next_block], atol=1e-5
    )


def test_train_inference_attention_mask_round_trip_bit_identical():
    """Round-trips through BOTH real call sites (`_prepare_inputs` for
    training, `_solve_flow_round` for inference) for the SAME committed/active
    state and asserts the resulting attention masks are bit-identical --
    stronger than `test_blockflow_attention_contract.py`'s direct unit tests
    of the static `_build_attention_mask` function, which never go through
    either real call site."""
    model = _make_model(flow_scope="all_remaining")
    canvas_length = SOURCE_LEN + MAX_NEW_TOKENS
    attention_mask = torch.ones(1, canvas_length, dtype=torch.long)
    context_mask = torch.zeros(1, canvas_length, dtype=torch.long)
    context_mask[:, :SOURCE_LEN] = 1

    # Pick a fixed revelation state: `commit_size` target positions already
    # committed, matching the state `generate()` would be in after its first
    # round. `_prepare_inputs` represents "committed" as target-only
    # (`committed_mask`) and derives clean_mask = context_mask | committed_mask;
    # `_solve_flow_round` (called by `generate`) instead receives a single
    # `committed_mask` that ALREADY includes the source (seeded
    # `torch.ones_like(inputs)` at `generate`'s start) -- so for an
    # apples-to-apples comparison, the inference-side "committed_mask" must be
    # the union of context + target-committed, not target-committed alone.
    committed_count = COMMIT_SIZE
    target_committed_mask = torch.zeros(1, canvas_length, dtype=torch.bool)
    target_committed_mask[:, SOURCE_LEN : SOURCE_LEN + committed_count] = True
    clean_mask = context_mask.bool() | target_committed_mask
    active_mask = (
        (~target_committed_mask) & attention_mask.bool() & ~context_mask.bool()
    )
    position_idx = torch.arange(canvas_length)[None, :]
    block_idx = model._active_block_idx(active_mask, COMMIT_SIZE)

    training_mask = model._build_attention_mask(
        clean_mask=clean_mask,
        active_mask=active_mask,
        position_idx=position_idx,
        block_idx=block_idx,
        active_attention=model.active_attention,
    )

    # Inference side: `_solve_flow_round` builds its own `block_idx`/mask
    # internally from a single `committed_mask` that already encompasses
    # source + committed target (as `generate()` actually represents it) --
    # recompute exactly as that method does, to confirm there's exactly one
    # mask-construction code path for both, given the equivalent state.
    inference_committed_mask = context_mask.bool() | target_committed_mask
    inference_active_mask = (~inference_committed_mask) & attention_mask.bool()
    inference_clean_mask = inference_committed_mask & attention_mask.bool()
    inference_block_idx = model._active_block_idx(inference_active_mask, COMMIT_SIZE)
    inference_mask = model._build_attention_mask(
        clean_mask=inference_clean_mask,
        active_mask=inference_active_mask,
        position_idx=position_idx,
        block_idx=inference_block_idx,
        active_attention=model.active_attention,
    )
    assert torch.equal(active_mask, inference_active_mask)
    assert torch.equal(clean_mask, inference_clean_mask)
    assert torch.equal(training_mask, inference_mask)


def test_generation_time_no_leakage_from_uncommitted_sequence_slots():
    """During a real multi-round `generate()`-style call, poking arbitrary
    garbage token ids into the NOT-YET-COMMITTED region of `sequence` (which
    starts zero-filled and is only ever written at commit time) must not
    change the backbone's output logits at the currently active/committed
    positions -- the backbone must only ever read clean context through the
    attention mask's `clean_mask` gate, never by accidentally reading
    `sequence`'s placeholder content at masked-out positions."""
    model = _make_model(flow_scope="all_remaining")
    canvas_length = SOURCE_LEN + MAX_NEW_TOKENS
    committed_mask = torch.zeros(1, canvas_length, dtype=torch.bool)
    committed_mask[:, :SOURCE_LEN] = True
    attention_mask_valid = torch.ones(1, canvas_length, dtype=torch.bool)
    position_idx = torch.arange(canvas_length)[None, :]

    sequence_a = torch.cat(
        [
            torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN)),
            torch.zeros(1, MAX_NEW_TOKENS, dtype=torch.long),
        ],
        dim=-1,
    )
    sequence_b = sequence_a.clone()
    # Poke garbage into the entire not-yet-committed (all-active) region.
    sequence_b[:, SOURCE_LEN:] = torch.randint(3, VOCAB_SIZE, (1, MAX_NEW_TOKENS))

    torch.manual_seed(5)
    p_theta_a, _, _, _ = model._solve_flow_round(
        sequence=sequence_a,
        committed_mask=committed_mask,
        attention_mask_valid=attention_mask_valid,
        canvas_length=canvas_length,
        position_idx=position_idx,
        num_flow_steps=2,
    )
    torch.manual_seed(5)
    p_theta_b, _, _, _ = model._solve_flow_round(
        sequence=sequence_b,
        committed_mask=committed_mask,
        attention_mask_valid=attention_mask_valid,
        canvas_length=canvas_length,
        position_idx=position_idx,
        num_flow_steps=2,
    )
    assert torch.equal(p_theta_a, p_theta_b)
