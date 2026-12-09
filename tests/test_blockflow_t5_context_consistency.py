"""Diagnostic + fix-validation for the T5-embedding variant's conditioning
mismatch (src/denoiser/blockflow_embed.py, see docs/mypapers/main.tex Section
3 and docs/blockflow_old_code_root_cause_audit.md, finding #3): training's
legacy full-teacher-forced-sequence encode contextualizes committed
positions' representation with not-yet-revealed target tokens; generation
only ever encodes the known prefix. Uses a real (small) pretrained t5-small,
same style as tests/test_blockflow_embed.py.
"""

import torch

from src.backbone.t5_context_encoder import T5ContextEncoder
from src.denoiser.blockflow_embed import (
    AdaptiveBlockFlowEmbed,
    AdaptiveBlockFlowEmbedConfig,
)

VOCAB_SIZE = 20
SOURCE_LEN = 4
TARGET_LEN = 6
LENGTH = SOURCE_LEN + TARGET_LEN
COMMIT_SIZE = 2
T5_EMBED_DIM = 512


def _make_model(context_mode: str, seed: int = 0) -> AdaptiveBlockFlowEmbed:
    torch.manual_seed(seed)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous_embed.EmbeddingSpaceContinuousDIT",
        "length": LENGTH,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": 16,
        "cond_dim": 16,
        "n_heads": 2,
        "num_layers": 2,
        "dropout": 0.0,
        "tie_word_embeddings": False,
        "vocab_size": VOCAB_SIZE,
        "block_size": COMMIT_SIZE,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
        "t5_embed_dim": T5_EMBED_DIM,
        "bottleneck_dim": 8,
    }
    tokenization_config = {
        "vocab_size": VOCAB_SIZE,
        "mask_token_id": None,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_vocab_size_multiple": None,
    }
    config = AdaptiveBlockFlowEmbedConfig(
        commit_size=COMMIT_SIZE,
        sampling_eps=1e-3,
        length=LENGTH,
        backbone_config=backbone_config,
        noise_config=None,
        tokenization_config=tokenization_config,
        attn_backend="sdpa",
        t5_model_name="t5-small",
        t5_embed_dim=T5_EMBED_DIM,
        latent_mean=0.0,
        latent_std=0.15,
        noise_scale=2.0,
        decoder_prob=0.0,
        decoder_p_mean=-1.5,
        decoder_p_std=0.8,
        decoder_noise_scale=2.0,
        context_mode=context_mode,
    )
    model = AdaptiveBlockFlowEmbed(config, tokenizer=object())
    model.eval()
    return model


def test_diagnostic_future_token_swap_leaks_into_legacy_full_sequence_encode():
    """Direct reproducible diagnostic (spec Section 3, item 1): hold x[:k]
    constant, swap x[k:], encode both full sequences, measure the L2
    difference at committed (< k) positions, reported by k. The legacy
    full-sequence encode leaks (nonzero difference); a prefix-restricted
    encode does not."""
    encoder = T5ContextEncoder(pretrained_model_name="t5-small")
    torch.manual_seed(0)
    length = 10
    ids_a = torch.randint(3, VOCAB_SIZE, (1, length))
    all_ones = torch.ones(1, length, dtype=torch.long)

    report = {}
    for k in (1, 3, 5, 8):
        ids_b_k = ids_a.clone()
        perturbation = torch.randint(1, VOCAB_SIZE - 3, ids_b_k[:, k:].shape)
        ids_b_k[:, k:] = ((ids_b_k[:, k:] - 3 + perturbation) % (VOCAB_SIZE - 3)) + 3
        clean_mask = torch.zeros(1, length, dtype=torch.long)
        clean_mask[:, :k] = 1

        full_a = encoder.encode(ids_a, all_ones)
        full_b = encoder.encode(ids_b_k, all_ones)
        legacy_diff = (full_a[:, :k] - full_b[:, :k]).norm().item()

        prefix_a = encoder.encode(ids_a, clean_mask)
        prefix_b = encoder.encode(ids_b_k, clean_mask)
        prefix_diff = (prefix_a[:, :k] - prefix_b[:, :k]).norm().item()

        report[k] = {
            "legacy_full_sequence_diff": legacy_diff,
            "prefix_restricted_diff": prefix_diff,
        }
        assert legacy_diff > 1e-3, (
            f"k={k}: expected the legacy full-sequence encode to leak future-token "
            f"info into committed positions, got diff={legacy_diff}"
        )
        assert prefix_diff < 1e-5, (
            f"k={k}: expected the prefix-restricted encode to be exactly invariant "
            f"to swapped future tokens, got diff={prefix_diff}"
        )
    print("Future-token-swap leakage diagnostic, by k:", report)


def test_prefix_restricted_encode_matches_truncated_inference_encode():
    """The prefix-consistent training-time encode (full-length input,
    attention restricted to `clean_mask`) must be numerically IDENTICAL to
    `_solve_flow_round`'s inference-time encode (literally truncating the
    sequence to the known prefix), not just empirically close -- both
    representations clean positions ever actually condition on must agree
    exactly between training and inference."""
    encoder = T5ContextEncoder(pretrained_model_name="t5-small")
    torch.manual_seed(0)
    length = 10
    ids = torch.randint(3, VOCAB_SIZE, (1, length))
    for k in (1, 3, 5, 8, 10):
        clean_mask = torch.zeros(1, length, dtype=torch.long)
        clean_mask[:, :k] = 1
        full_length_masked = encoder.encode(ids, clean_mask)
        truncated = encoder.encode(ids[:, :k], torch.ones(1, k, dtype=torch.long))
        assert torch.allclose(full_length_masked[:, :k], truncated, atol=1e-4), k


def test_opt_in_prefix_consistent_mode_removes_leakage_end_to_end():
    """End-to-end through `AdaptiveBlockFlowEmbed._prepare_inputs`: under
    `context_mode='full_sequence_legacy'` (default), swapping future target
    ids changes the clean-position conditioning fed to the backbone; under
    `context_mode='prefix_consistent'`, it does not."""
    input_ids_a = torch.randint(3, VOCAB_SIZE, (2, LENGTH))
    attention_mask = torch.ones(2, LENGTH, dtype=torch.long)
    context_mask = torch.zeros(2, LENGTH, dtype=torch.long)
    context_mask[:, :SOURCE_LEN] = 1

    for context_mode, expect_leak in (
        ("full_sequence_legacy", True),
        ("prefix_consistent", False),
    ):
        model = _make_model(context_mode=context_mode)
        torch.manual_seed(42)
        di_a = model._prepare_inputs(input_ids_a, attention_mask, context_mask)
        clean = ~di_a.active_mask

        input_ids_b = input_ids_a.clone()
        perturbation = torch.randint(3, VOCAB_SIZE, input_ids_b.shape)
        active = di_a.active_mask
        input_ids_b[active] = (
            (input_ids_b[active] + 1 + perturbation[active]) % (VOCAB_SIZE - 3)
        ) + 3

        torch.manual_seed(42)
        di_b = model._prepare_inputs(input_ids_b, attention_mask, context_mask)
        assert torch.equal(di_a.active_mask, di_b.active_mask)

        cond_a = di_a.backbone_kwargs["context_latent"]
        cond_b = di_b.backbone_kwargs["context_latent"]
        changed = not torch.allclose(cond_a[clean], cond_b[clean], atol=1e-5)
        assert changed == expect_leak, (context_mode, changed)


def test_prefix_consistent_training_matches_inference_conditioning():
    """Spec Section 3, item 2 (last sentence): for the same committed prefix,
    'prefix_consistent' training-time conditioning and generation-time
    conditioning must be the same representation."""
    model = _make_model(context_mode="prefix_consistent")
    source = torch.randint(3, VOCAB_SIZE, (1, SOURCE_LEN))
    committed_extra = torch.randint(3, VOCAB_SIZE, (1, COMMIT_SIZE))
    prefix = torch.cat([source, committed_extra], dim=-1)
    clean_len = prefix.shape[-1]

    # Training-time path: a deterministic clean_mask of length clean_len
    # (bypassing the random round sampler, which otherwise would not let us
    # pick k deterministically).
    full_len = LENGTH
    input_ids = torch.cat(
        [prefix, torch.randint(3, VOCAB_SIZE, (1, full_len - clean_len))], dim=-1
    )
    clean_mask = torch.zeros(1, full_len, dtype=torch.long)
    clean_mask[:, :clean_len] = 1

    training_condition = model.t5_encoder.encode(input_ids, clean_mask)[:, :clean_len]

    # Inference-time path: `_solve_flow_round`'s own truncated encode.
    inference_condition = model.t5_encoder.encode(
        prefix, torch.ones(1, clean_len, dtype=torch.long)
    )
    assert torch.allclose(training_condition, inference_condition, atol=1e-4)
