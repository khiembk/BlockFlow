"""Correctness gates 3, 4, 7, 9 (BlockFlow P9 Sec 7) for `src.denoiser.setflow`
-- tiny synthetic dims (no GPU required), per the spec's own "Test tiny
synthetic L as well, with one known start token" instruction.
"""
import copy

import pytest
import torch

from src.denoiser.setflow import SetFlow, SetFlowConfig
from src.denoiser.setflow_order import build_dual_copy_keep_mask


class _DummyTokenizer:
    pass


# SetFlowConfig only overrides bos/eos from cls_token_id/sep_token_id when
# BOTH are present in `tokenization_config` (BERT-family packed-data
# contract, Sec 3) -- these tests pass bos/eos directly as plain kwargs
# with no `tokenization_config`, so they pass through unchanged. Real BERT
# CLS/SEP ids (101/102) are used here for realism, with a vocab large
# enough to contain them. See TestGpt2StyleBosEqualsEos below for the
# tokenizer-aware resolution path itself (P13).
BOS, EOS, MASK, PAD = 101, 102, 103, 0
VOCAB = 120


def build_model(length=12, hidden=24, heads=4, layers=2, num_flow_steps=4, seed=0):
    torch.manual_seed(seed)
    max_window = min(8, length - 1)
    desired_window = min(4, max_window)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": length,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": hidden,
        "cond_dim": hidden,
        "n_heads": heads,
        "num_layers": layers,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": VOCAB,
        "block_size": length,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
        "continuous_embedding_type": "shared_linear",
    }
    config = SetFlowConfig(
        length=length,
        backbone_config=backbone_config,
        noise_config=None,
        attn_backend="sdpa",
        vocab_size=VOCAB,
        mask_token_id=MASK,
        pad_token_id=PAD,
        bos_token_id=BOS,
        eos_token_id=EOS,
        ordering_horizon=length,
        desired_window=desired_window,
        max_window=max_window,
        order_grid_steps=length,
        num_flow_steps=num_flow_steps,
    )
    model = SetFlow(config, tokenizer=_DummyTokenizer())
    model.eval()
    return model


def break_zero_init_symmetry(model, seed=0):
    """`DDiTBlock.adaLN_modulation` and `DDiTFinalLayer.{adaLN_modulation,
    linear}` are zero-initialized throughout this codebase (AdaLN-zero
    convention) -- at init every transformer block is an exact identity
    map (gate_msa=gate_mlp=0) and `output_layer.linear` maps everything to
    zero, so NO test that inspects logits or cross-position mixing is
    meaningful until these are nudged off zero, matching the leakage gate's
    own "(nonzero weights/gates, dropout off)" requirement."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.backbone.blocks:
            block.adaLN_modulation.weight.copy_(
                torch.randn(block.adaLN_modulation.weight.shape, generator=g) * 0.1
            )
            block.adaLN_modulation.bias.copy_(
                torch.randn(block.adaLN_modulation.bias.shape, generator=g) * 0.1
            )
        out_layer = model.backbone.output_layer
        out_layer.adaLN_modulation.weight.copy_(
            torch.randn(out_layer.adaLN_modulation.weight.shape, generator=g) * 0.1
        )
        out_layer.adaLN_modulation.bias.copy_(
            torch.randn(out_layer.adaLN_modulation.bias.shape, generator=g) * 0.1
        )
        out_layer.linear.weight.copy_(
            torch.randn(out_layer.linear.weight.shape, generator=g) * 0.1
        )
        out_layer.linear.bias.copy_(
            torch.randn(out_layer.linear.bias.shape, generator=g) * 0.1
        )
    return model


def make_packed_batch(batch_size, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, VOCAB, (batch_size, length), generator=g)
    ids[:, 0] = BOS
    return ids


class TestTrainingForwardShapesAndLoss:
    def test_basic_forward_loss_finite(self):
        model = build_model()
        ids = make_packed_batch(3, model.length)
        out = model(input_ids=ids)
        assert out.logits.shape == (3, model.length - 1, VOCAB)
        assert torch.isfinite(out.loss)

    def test_rejects_padded_rows(self):
        model = build_model()
        ids = make_packed_batch(2, model.length)
        mask = torch.ones_like(ids)
        mask[0, -1] = 0
        with pytest.raises(ValueError):
            model(input_ids=ids, attention_mask=mask)

    def test_rejects_missing_bos(self):
        model = build_model()
        ids = make_packed_batch(2, model.length)
        ids[0, 0] = 5  # not BOS
        with pytest.raises(ValueError):
            model(input_ids=ids)

    def test_rejects_wrong_length(self):
        model = build_model(length=12)
        ids = make_packed_batch(2, 10)
        with pytest.raises(ValueError):
            model(input_ids=ids)


class TestGradientFlowUnlocksAfterZeroInitWarmup:
    def test_all_params_eventually_get_gradient(self):
        # DDiTFinalLayer/adaLN_modulation are zero-initialized throughout this
        # codebase (deliberate AdaLN-zero convention) -- gradient to upstream
        # transformer-body params is exactly zero at initialization and
        # "unlocks" over the first couple of optimizer steps as those zero
        # layers become nonzero. This is expected/shared with
        # AdaptiveBlockFlow, not a SetFlow-specific bug -- this test pins
        # that behavior so a real wiring bug (gradient stuck at a *constant*
        # small count forever) would be caught.
        model = build_model()
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        ids = make_packed_batch(3, model.length)
        total = sum(1 for _ in model.parameters())
        nonzero_counts = []
        for _ in range(4):
            opt.zero_grad()
            out = model(input_ids=ids)
            out.loss.backward()
            nonzero_counts.append(
                sum(
                    1
                    for p in model.parameters()
                    if p.grad is not None and p.grad.norm().item() > 0
                )
            )
            opt.step()
        assert nonzero_counts[-1] == total
        assert nonzero_counts[0] < total  # confirms the zero-init effect is real


class TestNonVacuousLeakage:
    """Gate 3: perturbing a clean target that comes AFTER a given noisy
    query in reveal order (or a sibling noisy query) must not change that
    query's logits; perturbing an EARLIER clean target must."""

    def test_future_clean_perturbation_does_not_leak(self):
        model = build_model(length=8, num_flow_steps=2)
        break_zero_init_symmetry(model, seed=1)
        length = model.length
        ids = make_packed_batch(1, length)
        perm = torch.arange(length).unsqueeze(0)  # identity order: BOS,1,2,...,L-1
        clean_ids = torch.gather(ids, dim=-1, index=perm)
        labels = clean_ids[:, 1:]
        tau = torch.full((1, length - 1), 0.5)
        t_phys = model._time_reparam.tau_to_t(tau).float()

        torch.manual_seed(0)
        z = torch.randn(1, length - 1, VOCAB)
        z = z * (1 - t_phys[..., None])
        z.scatter_add_(-1, labels[..., None], t_phys[..., None])

        def logits_for(clean_ids_variant):
            clean_h = model.backbone.vocab_embed(clean_ids_variant)
            noisy_h = z @ model.backbone.vocab_embed.embedding
            inputs_embeds = torch.cat([clean_h, noisy_h], dim=1)
            position_ids = torch.cat([perm, perm[:, 1:]], dim=1)
            network_time = torch.cat(
                [torch.ones(1, length), tau], dim=1
            )
            keep = build_dual_copy_keep_mask(length)
            attn = model._preprocess_attention_mask(
                keep[None, None], dtype=torch.float32
            )
            h, cond = model.backbone.run_mixed_hidden(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                network_time=network_time,
                attention_mask=attn,
            )
            return model.backbone.output_layer(h[:, length:], cond[:, length:])

        base_logits = logits_for(clean_ids)

        # Query index 0 (the first noisy query, clean rank 1) must be
        # unaffected by perturbing a LATER clean target (clean rank 3, say).
        perturbed = clean_ids.clone()
        perturbed[0, 3] = (perturbed[0, 3] + 7) % VOCAB
        perturbed_logits = logits_for(perturbed)
        torch.testing.assert_close(base_logits[0, 0], perturbed_logits[0, 0])

        # ...but perturbing an EARLIER clean target (clean rank 0 == BOS, or
        # for a later query, an earlier target) DOES change a later query's
        # logits -- confirms the model isn't trivially ignoring context.
        last_query_idx = length - 2
        perturbed_early = clean_ids.clone()
        perturbed_early[0, 1] = (perturbed_early[0, 1] + 7) % VOCAB
        perturbed_early_logits = logits_for(perturbed_early)
        assert not torch.allclose(
            base_logits[0, last_query_idx], perturbed_early_logits[0, last_query_idx]
        )

    def test_sibling_noisy_perturbation_does_not_leak(self):
        model = build_model(length=8, num_flow_steps=2)
        break_zero_init_symmetry(model, seed=1)
        length = model.length
        ids = make_packed_batch(1, length)
        perm = torch.arange(length).unsqueeze(0)
        clean_ids = torch.gather(ids, dim=-1, index=perm)
        labels = clean_ids[:, 1:]
        tau = torch.full((1, length - 1), 0.5)
        t_phys = model._time_reparam.tau_to_t(tau).float()
        z = torch.randn(1, length - 1, VOCAB)
        z = z * (1 - t_phys[..., None])
        z.scatter_add_(-1, labels[..., None], t_phys[..., None])

        def logits_for(z_variant):
            clean_h = model.backbone.vocab_embed(clean_ids)
            noisy_h = z_variant @ model.backbone.vocab_embed.embedding
            inputs_embeds = torch.cat([clean_h, noisy_h], dim=1)
            position_ids = torch.cat([perm, perm[:, 1:]], dim=1)
            network_time = torch.cat([torch.ones(1, length), tau], dim=1)
            keep = build_dual_copy_keep_mask(length)
            attn = model._preprocess_attention_mask(
                keep[None, None], dtype=torch.float32
            )
            h, cond = model.backbone.run_mixed_hidden(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                network_time=network_time,
                attention_mask=attn,
            )
            return model.backbone.output_layer(h[:, length:], cond[:, length:])

        base_logits = logits_for(z)
        z_perturbed = z.clone()
        z_perturbed[0, -1] += 5.0  # perturb the LAST noisy query's z only
        perturbed_logits = logits_for(z_perturbed)
        # Query 0's logits must be identical -- it never attends to sibling
        # noisy queries, per the mask contract.
        torch.testing.assert_close(base_logits[0, 0], perturbed_logits[0, 0])
        # The perturbed query's own logits must change.
        assert not torch.allclose(base_logits[0, -1], perturbed_logits[0, -1])


class TestBatchedVsIndependentForwardParity:
    """Gate 4: the dense dual-copy batched forward must equal, for each
    query, an independent per-query forward restricted to exactly that
    query's visible prefix (clean context up to its rank, plus only its own
    noisy state)."""

    def test_each_query_logit_matches_independent_prefix_forward(self):
        model = build_model(length=6, num_flow_steps=2)
        break_zero_init_symmetry(model, seed=2)
        length = model.length
        ids = make_packed_batch(1, length)
        perm = torch.arange(length).unsqueeze(0)
        clean_ids = torch.gather(ids, dim=-1, index=perm)
        labels = clean_ids[:, 1:]
        tau = torch.rand(1, length - 1)
        t_phys = model._time_reparam.tau_to_t(tau).float()
        torch.manual_seed(1)
        z = torch.randn(1, length - 1, VOCAB)
        z = z * (1 - t_phys[..., None])
        z.scatter_add_(-1, labels[..., None], t_phys[..., None])

        clean_h = model.backbone.vocab_embed(clean_ids)
        noisy_h = z @ model.backbone.vocab_embed.embedding
        inputs_embeds = torch.cat([clean_h, noisy_h], dim=1)
        position_ids = torch.cat([perm, perm[:, 1:]], dim=1)
        network_time = torch.cat([torch.ones(1, length), tau], dim=1)
        keep = build_dual_copy_keep_mask(length)
        attn = model._preprocess_attention_mask(keep[None, None], dtype=torch.float32)
        h, cond = model.backbone.run_mixed_hidden(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            network_time=network_time,
            attention_mask=attn,
        )
        batched_logits = model.backbone.output_layer(h[:, length:], cond[:, length:])

        for j in range(length - 1):
            # Independent forward: noisy query j sees clean ranks [0..j]
            # (QC[j,c] = c<=j in the dual-copy mask) -- NOT rank j+1, which
            # is the query's own clean label and must stay excluded.
            prefix_clean_ids = clean_ids[:, : j + 1]  # clean ranks 0..j
            prefix_positions = perm[:, : j + 1]
            solo_clean_h = model.backbone.vocab_embed(prefix_clean_ids)
            solo_noisy_h = (z[:, j : j + 1]) @ model.backbone.vocab_embed.embedding
            solo_embeds = torch.cat([solo_clean_h, solo_noisy_h], dim=1)
            solo_positions = torch.cat(
                [prefix_positions, perm[:, j + 1 : j + 2]], dim=1
            )
            C = prefix_clean_ids.shape[-1]
            solo_time = torch.cat(
                [torch.ones(1, C), tau[:, j : j + 1]], dim=1
            )
            from src.denoiser.setflow_order import build_generation_keep_mask

            solo_keep = build_generation_keep_mask(num_clean=C, num_candidates=1)
            solo_attn = model._preprocess_attention_mask(
                solo_keep[None, None], dtype=torch.float32
            )
            solo_h, solo_cond = model.backbone.run_mixed_hidden(
                inputs_embeds=solo_embeds,
                position_ids=solo_positions,
                network_time=solo_time,
                attention_mask=solo_attn,
            )
            solo_logits = model.backbone.output_layer(
                solo_h[:, C:], solo_cond[:, C:]
            )
            torch.testing.assert_close(
                batched_logits[0, j], solo_logits[0, 0], atol=1e-4, rtol=1e-3
            )


class TestCheckpointRoundTrip:
    """Gate 7 (simplified): strict state-dict save/reload must reproduce
    identical outputs."""

    def test_state_dict_round_trip_matches(self, tmp_path):
        # `_prepare_inputs` draws a fresh random order + Gaussian z on every
        # call (training is inherently stochastic) -- pin the global RNG
        # identically before each forward so only the WEIGHTS differ between
        # comparisons, not the random order/noise draws too.
        model = build_model(seed=0)
        break_zero_init_symmetry(model, seed=1)
        ids = make_packed_batch(2, model.length, seed=2)
        torch.manual_seed(42)
        with torch.no_grad():
            out_before = model(input_ids=ids)

        ckpt_path = tmp_path / "setflow_tiny.pt"
        torch.save(model.state_dict(), ckpt_path)

        model2 = build_model(seed=123)  # different init
        break_zero_init_symmetry(model2, seed=99)  # different symmetry-break too
        torch.manual_seed(42)
        with torch.no_grad():
            out_different_init = model2(input_ids=ids)
        assert not torch.allclose(out_before.loss, out_different_init.loss)

        state_dict = torch.load(ckpt_path, weights_only=True)
        missing, unexpected = model2.load_state_dict(state_dict, strict=True)
        assert not missing and not unexpected
        torch.manual_seed(42)
        with torch.no_grad():
            out_after = model2(input_ids=ids)
        torch.testing.assert_close(out_before.loss, out_after.loss)
        torch.testing.assert_close(out_before.logits, out_after.logits)


# P13: GPT-2's bos_token_id == eos_token_id == 50256 is the tokenizer's own
# real convention (not a BERT-style fallback artifact) -- SetFlowConfig
# must resolve both to the SAME id via `tokenization_config` (no cls/sep
# present) rather than forcing them apart, and SetFlow's forward/generation
# must function correctly with bos==eos (it never reads eos_token_id
# functionally, only bos_token_id to fix the canvas's first position).
GPT2_BOS = GPT2_EOS = 50256
GPT2_VOCAB = 50258  # len(tokenizer) after maybe_add_missing_special_tokens adds a mask token


def build_gpt2_style_model(length=12, hidden=24, heads=4, layers=2, num_flow_steps=4, seed=0):
    torch.manual_seed(seed)
    max_window = min(8, length - 1)
    desired_window = min(4, max_window)
    backbone_config = {
        "_target_": "src.backbone.dit_continuous.ContinuousDIT",
        "length": length,
        "causal_attention": False,
        "adaln": True,
        "hidden_size": hidden,
        "cond_dim": hidden,
        "n_heads": heads,
        "num_layers": layers,
        "dropout": 0.0,
        "tie_word_embeddings": True,
        "vocab_size": GPT2_VOCAB,
        "block_size": length,
        "attn_backend": "sdpa",
        "pretrained_model_name_or_path": None,
        "continuous_embedding_type": "shared_linear",
    }
    tokenization_config = {
        "vocab_size": GPT2_VOCAB,
        "mask_token_id": GPT2_VOCAB - 1,
        "bos_token_id": GPT2_BOS,
        "pad_token_id": GPT2_EOS,  # PAD aliases EOS, like real GPT-2
        "eos_token_id": GPT2_EOS,
        "pad_vocab_size_multiple": 1,
        "cls_token_id": None,
        "sep_token_id": None,
    }
    config = SetFlowConfig(
        length=length,
        backbone_config=backbone_config,
        noise_config=None,
        attn_backend="sdpa",
        tokenization_config=tokenization_config,
        ordering_horizon=length,
        desired_window=desired_window,
        max_window=max_window,
        order_grid_steps=length,
        num_flow_steps=num_flow_steps,
    )
    model = SetFlow(config, tokenizer=_DummyTokenizer())
    model.eval()
    return model


class TestGpt2StyleBosEqualsEos:
    def test_tokenization_config_resolves_bos_equals_eos(self):
        model = build_gpt2_style_model()
        assert model.bos_token_id == GPT2_BOS
        assert model.eos_token_id == GPT2_EOS
        assert model.bos_token_id == model.eos_token_id
        assert model.vocab_size == GPT2_VOCAB

    def test_forward_loss_finite_with_bos_equals_eos(self):
        model = build_gpt2_style_model()
        ids = torch.randint(4, GPT2_VOCAB, (3, model.length))
        ids[:, 0] = GPT2_BOS
        out = model(input_ids=ids)
        assert out.logits.shape == (3, model.length - 1, GPT2_VOCAB)
        assert torch.isfinite(out.loss)

    def test_generation_fills_every_position_without_eos_truncation(self):
        model = build_gpt2_style_model(length=16)
        break_zero_init_symmetry(model, seed=7)
        sequences = model.generate(base_seed=0, schedule_seed=1, device="cpu")
        assert sequences.shape == (1, 16)
        assert sequences[0, 0].item() == GPT2_BOS
        # No position is left unfilled, and generation doesn't stop early
        # just because an internal position happens to decode to the
        # bos==eos id -- every one of the other 15 positions is some valid
        # vocab id (no sentinel/uninitialized value remains).
        assert (sequences[0] >= 0).all() and (sequences[0] < GPT2_VOCAB).all()
