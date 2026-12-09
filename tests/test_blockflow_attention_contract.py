"""Correctness checks for `AdaptiveBlockFlow._build_attention_mask`'s three
`active_attention` modes (spec Section 6.1; see docs/mypapers/main.tex and
docs/blockflow_old_code_root_cause_audit.md, finding #2).

Direct, CPU-only checks against the static mask builder and, for the
perturbation-invariance claims, a tiny real backbone forward pass -- same
style as `tests/test_blockflow.py`.
"""

import torch

from src.denoiser.base import DenoiserInput
from src.denoiser.blockflow import AdaptiveBlockFlow, AdaptiveBlockFlowConfig

VOCAB_SIZE = 20
SOURCE_LEN = 4
COMMIT_SIZE = 2
NUM_BLOCKS = 3
TARGET_LEN = COMMIT_SIZE * NUM_BLOCKS  # 6: three full active blocks, nothing committed
LENGTH = SOURCE_LEN + TARGET_LEN


def _toy_scene():
    """One batch element, round k=0: source clean, no committed targets, the
    whole TARGET_LEN-length target span active (three COMMIT_SIZE blocks)."""
    clean_mask = torch.zeros(1, LENGTH, dtype=torch.bool)
    clean_mask[:, :SOURCE_LEN] = True
    active_mask = ~clean_mask
    position_idx = torch.arange(LENGTH)[None, :]
    block_idx = _block_idx(active_mask)
    return clean_mask, active_mask, position_idx, block_idx


def _block_idx(active_mask: torch.BoolTensor) -> torch.LongTensor:
    active_rank = torch.cumsum(active_mask.to(torch.long), dim=-1) - 1
    return torch.div(active_rank.clamp(min=0), COMMIT_SIZE, rounding_mode="floor")


def _block_slice(block: int) -> slice:
    start = SOURCE_LEN + block * COMMIT_SIZE
    return slice(start, start + COMMIT_SIZE)


def test_clean_queries_always_causal_regardless_of_active_attention():
    """Clean (source/committed) queries' attention to clean keys never
    changes with `active_attention` -- only active-to-active attention does."""
    clean_mask, active_mask, position_idx, block_idx = _toy_scene()
    masks = {
        mode: AdaptiveBlockFlow._build_attention_mask(
            clean_mask=clean_mask,
            active_mask=active_mask,
            position_idx=position_idx,
            block_idx=block_idx,
            active_attention=mode,
        )
        for mode in ("isolated_blocks", "joint_bidirectional", "block_causal")
    }
    clean_rows = clean_mask[0].nonzero(as_tuple=True)[0]
    reference = masks["isolated_blocks"][0, clean_rows]
    for mode, mask in masks.items():
        assert torch.equal(mask[0, clean_rows], reference), mode


def test_active_queries_always_see_all_clean_keys():
    """Spec: active queries may attend to all committed positions, including
    (for a future out-of-order Stage-2 controller) ones later than the
    query -- never causally restricted. Holds in every mode."""
    clean_mask, active_mask, position_idx, block_idx = _toy_scene()
    for mode in ("isolated_blocks", "joint_bidirectional", "block_causal"):
        mask = AdaptiveBlockFlow._build_attention_mask(
            clean_mask=clean_mask,
            active_mask=active_mask,
            position_idx=position_idx,
            block_idx=block_idx,
            active_attention=mode,
        )
        active_rows = active_mask[0].nonzero(as_tuple=True)[0]
        clean_cols = clean_mask[0].nonzero(as_tuple=True)[0]
        assert mask[0][active_rows][:, clean_cols].all(), mode


def test_isolated_blocks_mask_exact_shape():
    """`isolated_blocks`: an active query sees its own block's active keys
    only, never a sibling block's (in either direction)."""
    clean_mask, active_mask, position_idx, block_idx = _toy_scene()
    mask = AdaptiveBlockFlow._build_attention_mask(
        clean_mask=clean_mask,
        active_mask=active_mask,
        position_idx=position_idx,
        block_idx=block_idx,
        active_attention="isolated_blocks",
    )
    for q_block in range(NUM_BLOCKS):
        q = _block_slice(q_block)
        for k_block in range(NUM_BLOCKS):
            k = _block_slice(k_block)
            expected = q_block == k_block
            # all-or-nothing per block pair:
            assert bool(mask[0, q, k].all()) == expected
            assert bool(mask[0, q, k].any()) == expected


def test_joint_bidirectional_mask_is_unrestricted():
    """`joint_bidirectional`: every active position attends to every other
    active position, across all blocks."""
    clean_mask, active_mask, position_idx, block_idx = _toy_scene()
    mask = AdaptiveBlockFlow._build_attention_mask(
        clean_mask=clean_mask,
        active_mask=active_mask,
        position_idx=position_idx,
        block_idx=block_idx,
        active_attention="joint_bidirectional",
    )
    active_rows = active_mask[0].nonzero(as_tuple=True)[0]
    assert mask[0][active_rows][:, active_rows].all()


def test_block_causal_mask_sees_earlier_not_later_blocks():
    """`block_causal`: a block may attend to its own block and any EARLIER
    block, but never a later one."""
    clean_mask, active_mask, position_idx, block_idx = _toy_scene()
    mask = AdaptiveBlockFlow._build_attention_mask(
        clean_mask=clean_mask,
        active_mask=active_mask,
        position_idx=position_idx,
        block_idx=block_idx,
        active_attention="block_causal",
    )
    for q_block in range(NUM_BLOCKS):
        q = _block_slice(q_block)
        for k_block in range(NUM_BLOCKS):
            k = _block_slice(k_block)
            expected = k_block <= q_block
            assert bool(mask[0, q, k].all()) == expected
            assert bool(mask[0, q, k].any()) == expected


def test_unknown_active_attention_mode_raises():
    clean_mask, active_mask, position_idx, block_idx = _toy_scene()
    try:
        AdaptiveBlockFlow._build_attention_mask(
            clean_mask=clean_mask,
            active_mask=active_mask,
            position_idx=position_idx,
            block_idx=block_idx,
            active_attention="not_a_real_mode",
        )
        assert False, "expected ValueError"
    except ValueError:
        pass


def _make_model(active_attention: str, seed: int = 0) -> AdaptiveBlockFlow:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": LENGTH,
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
        "eos_token_id": 2,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=LENGTH,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        active_attention=active_attention,
    )
    model = AdaptiveBlockFlow(config, tokenizer=object())
    model.eval()
    return model


def _warm_up_gates(model, clean_mask, active_mask, position_idx, block_idx):
    """DiT blocks are AdaLN-ZERO initialized (`adaLN_modulation` weight AND
    bias start at exactly zero), making every block an exact identity
    function at init -- hidden states would trivially equal each position's
    own input embedding regardless of the attention mask's correctness.
    Directly perturbing each block's `adaLN_modulation.bias` (constant,
    input-independent shift/scale/**gate** values, since weight stays zero)
    opens the residual gates deterministically, so the perturbation-
    invariance tests below actually exercise (and could actually fail on a
    broken) cross-position attention mask, not just compare each position to
    itself. Unrelated to -- and not a fix for -- the dummy forward pass; no
    training/optimizer involved.
    """
    del clean_mask, active_mask, position_idx, block_idx
    torch.manual_seed(999)
    with torch.no_grad():
        for block in model.backbone.blocks:
            block.adaLN_modulation.bias.copy_(
                torch.randn_like(block.adaLN_modulation.bias) * 0.5
            )
    model.eval()


def _run_hidden_states(model, ids, scene, seed):
    clean_mask, active_mask, position_idx, block_idx = scene
    torch.manual_seed(seed)
    t_per_block = torch.rand(1, int(block_idx.max().item()) + 1) * 0.998 + 0.001
    t = torch.gather(t_per_block, dim=1, index=block_idx)
    t_cond = torch.where(active_mask, t, torch.ones_like(t))
    x0_noise = torch.randn(1, LENGTH, VOCAB_SIZE)
    one_hot_target = torch.nn.functional.one_hot(ids, VOCAB_SIZE).float()
    continuous_states = (1 - t[..., None]) * x0_noise + t[..., None] * one_hot_target
    bool_mask = model._build_attention_mask(
        clean_mask=clean_mask,
        active_mask=active_mask,
        position_idx=position_idx,
        block_idx=block_idx,
        active_attention=model.active_attention,
    )
    bool_mask = bool_mask & torch.ones(1, LENGTH, dtype=torch.bool)[:, None, :]
    float_mask = model._preprocess_attention_mask(
        bool_mask[:, None, :, :], dtype=torch.float32
    )
    denoiser_inputs = DenoiserInput(
        xt=ids,
        x0=ids,
        attention_mask=float_mask,
        active_mask=active_mask,
        continuous_states=continuous_states,
        backbone_kwargs={"position_ids": position_idx, "t": t_cond},
    )
    with torch.no_grad():
        backbone_output = model._backbone_forward(
            denoiser_inputs, output_hidden_states=True
        )
        return backbone_output.hidden_states[0]


def _perturb(ids: torch.Tensor, block: slice) -> torch.Tensor:
    perturbed = ids.clone()
    perturbation = torch.randint(1, VOCAB_SIZE - 3, perturbed[:, block].shape)
    shifted = (perturbed[:, block] - 3 + perturbation) % (VOCAB_SIZE - 3)
    perturbed[:, block] = shifted + 3
    return perturbed


def test_isolated_blocks_perturbation_invariant_real_backbone():
    """Real attention output: perturbing block 2's ids must not change block
    0/1's (or the clean prefix's) hidden states under `isolated_blocks`."""
    model = _make_model("isolated_blocks")
    scene = _toy_scene()
    _warm_up_gates(model, *scene)
    last_block = _block_slice(NUM_BLOCKS - 1)
    ids_a = torch.randint(3, VOCAB_SIZE, (1, LENGTH))
    ids_b = _perturb(ids_a, last_block)

    out_a = _run_hidden_states(model, ids_a, scene, seed=7)
    out_b = _run_hidden_states(model, ids_b, scene, seed=7)

    unaffected = slice(0, SOURCE_LEN + 2 * COMMIT_SIZE)  # clean prefix + blocks 0,1
    assert torch.allclose(out_a[:, unaffected], out_b[:, unaffected], atol=1e-5)
    assert not torch.allclose(out_a[:, last_block], out_b[:, last_block], atol=1e-5)


def test_block_causal_later_block_sees_earlier_perturbation_not_reverse():
    """Real attention output: perturbing an EARLIER block changes a LATER
    block's hidden states under `block_causal`, but perturbing the LATER
    block never changes the earlier one's."""
    model = _make_model("block_causal")
    scene = _toy_scene()
    _warm_up_gates(model, *scene)
    block0, block1 = _block_slice(0), _block_slice(1)

    def run(ids):
        return _run_hidden_states(model, ids, scene, seed=3)

    ids_a = torch.randint(3, VOCAB_SIZE, (1, LENGTH))

    # Perturb block 0 (earlier): block 1 (later) is allowed to see it change.
    out_a, out_b = run(ids_a), run(_perturb(ids_a, block0))
    assert not torch.allclose(out_a[:, block1], out_b[:, block1], atol=1e-5)

    # Perturb block 1 (later): block 0 (earlier) must be completely unaffected.
    out_c = run(_perturb(ids_a, block1))
    assert torch.allclose(out_a[:, block0], out_c[:, block0], atol=1e-5)
    assert torch.allclose(out_a[:, :SOURCE_LEN], out_c[:, :SOURCE_LEN], atol=1e-5)
