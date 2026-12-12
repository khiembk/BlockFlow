#!/usr/bin/env python
"""P5 Part A: activation-scale diagnostic for the FLM-style `shared_linear`
continuous embedding (`continuous_embedding_type="shared_linear"`,
`src/backbone/dit_continuous.py`).

Measures the ACTUAL magnitude of the active noisy projection `z_tau @ E`
against the clean lookup `E[token]` (same shared `E = vocab_embed.embedding`
matrix) at a freshly-initialized model and at a real trained checkpoint --
the back-of-envelope Kaiming-uniform-init prediction (~6.3 vs ~0.036 std for
V=30522, d=256) is a hypothesis about INIT ONLY; this script measures what
is actually true after training, since weights evolve.

Does not modify any checkpoint or production code. Read-only / inference-only
(and one throwaway backward pass that is never applied via an optimizer).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from scripts.eval.generate_samples_blockflow import (
    build_lm1b_blockflow_model,
    load_blockflow_checkpoint,
)
from src.datasets.preprocessed_dataset import load_preprocessed_dataset

TAUS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]


def _stats(x: torch.Tensor) -> dict[str, Any]:
    """Per-row (last-dim) RMS/L2, plus global mean/std/quantiles. `x` is
    (N, d) -- already flattened to valid positions only by the caller."""
    x = x.detach().to(torch.float32)
    if x.numel() == 0:
        return {"n": 0}
    rms_per_row = x.pow(2).mean(dim=-1).sqrt()
    l2_per_row = x.norm(dim=-1)
    finite = torch.isfinite(x).all().item()
    return {
        "n": int(x.shape[0]),
        "mean": x.mean().item(),
        "std": x.std().item(),
        "rms_per_token_mean": rms_per_row.mean().item(),
        "l2_per_token_mean": l2_per_row.mean().item(),
        "p10": torch.quantile(x.flatten(), 0.10).item(),
        "p90": torch.quantile(x.flatten(), 0.90).item(),
        "all_finite": finite,
    }


class _Capture:
    """Forward-hook-based capture of pre-block-0 input and post-norm1
    output, without modifying `ContinuousDIT`'s source."""

    def __init__(self):
        self.pre_block0 = None
        self.post_norm1 = None

    def pre_hook(self, module, args, kwargs):
        # DDiTBlock.forward's first positional/keyword arg is the hidden
        # state `x`.
        self.pre_block0 = (args[0] if args else kwargs["x"]).detach().clone()

    def post_norm1_hook(self, module, args, output):
        self.post_norm1 = output.detach().clone()


def measure_one_model(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tau_values: list[float],
    base_seed: int,
    device: torch.device,
    label: str,
) -> dict[str, Any]:
    model = model.to(device)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device).bool()
    context_mask = torch.zeros_like(attention_mask)

    per_tau = []
    for tau in tau_values:
        torch.manual_seed(base_seed)
        tau_tensor = torch.full(
            (input_ids.shape[0],), float(tau), device=device, dtype=torch.float32
        )
        t_scalar = model._time_reparam.tau_to_t(tau_tensor)
        t_full = t_scalar[:, None].expand(-1, input_ids.shape[1])

        # Deliberately NOT using `force_full_active_revelation` here: that
        # context manager makes every position active, leaving zero
        # committed/clean positions -- this diagnostic needs REAL mixed
        # active/clean positions (the model's actual `_sample_revelation_masks`)
        # so the active-vs-clean scale comparison has both sides to compare.
        # `t` is still forced to the requested physical tau at every position
        # via the explicit `t=t_full` override (`_prepare_inputs` only calls
        # `_sample_active_flow_time` when `t is None`); clean positions'
        # conditioning time is separately pinned to 1.0 inside `_prepare_inputs`
        # regardless, same as real training.
        denoiser_inputs = model._prepare_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            context_mask=context_mask,
            t=t_full,
        )

        active_mask = denoiser_inputs.active_mask
        clean_mask = attention_mask & ~active_mask  # committed positions, padding excluded below
        valid = attention_mask.bool()
        active_valid = active_mask & valid
        clean_valid = clean_mask & valid

        with torch.no_grad():
            active_embed = model.backbone._embed_continuous(
                denoiser_inputs.continuous_states
            )
            clean_embed = model.backbone.vocab_embed(denoiser_inputs.xt)

        active_flat = active_embed[active_valid]
        clean_flat = clean_embed[clean_valid]

        capture = _Capture()
        h_pre = model.backbone.blocks[0].register_forward_pre_hook(
            capture.pre_hook, with_kwargs=True
        )
        h_post = model.backbone.blocks[0].norm1.register_forward_hook(
            capture.post_norm1_hook
        )
        try:
            backbone_output = model._backbone_forward(denoiser_inputs)
        finally:
            h_pre.remove()
            h_post.remove()
        logits = getattr(backbone_output, "logits", backbone_output)

        pre_block0_active = capture.pre_block0[active_valid]
        pre_block0_clean = capture.pre_block0[clean_valid]
        post_norm1_active = capture.post_norm1[active_valid]
        post_norm1_clean = capture.post_norm1[clean_valid]
        logits_active = logits[active_valid]

        active_stats = _stats(active_flat)
        clean_stats = _stats(clean_flat)
        ratio = (
            active_stats["rms_per_token_mean"] / clean_stats["rms_per_token_mean"]
            if clean_stats.get("rms_per_token_mean", 0) not in (0, None)
            and clean_stats["n"] > 0
            else None
        )

        per_tau.append(
            {
                "tau": tau,
                "t_mapped": float(t_scalar[0].item()),
                "num_active_valid": int(active_valid.sum().item()),
                "num_clean_valid": int(clean_valid.sum().item()),
                "active_embed_z_at_E": active_stats,
                "clean_embed_E_token": clean_stats,
                "active_over_clean_rms_ratio": ratio,
                "pre_block0_active": _stats(pre_block0_active),
                "pre_block0_clean": _stats(pre_block0_clean),
                "post_norm1_active": _stats(post_norm1_active),
                "post_norm1_clean": _stats(post_norm1_clean),
                "logits_active": _stats(logits_active),
            }
        )

    return {"label": label, "per_tau": per_tau}


def measure_realistic_training_times(
    model, input_ids, attention_mask, device, n_samples=4, seed=999
):
    """A few `t` draws from the model's REAL training-time sampling
    distribution (`_sample_active_flow_time`, uniform in reparameterized
    tau, mapped to raw `t` internally), to contrast with the fixed physical-
    tau grid above. `_sample_active_flow_time` returns `t` only (already
    tau->t mapped) -- report `t`'s mean/min/max, not a separate tau value,
    since the sampled tau itself isn't returned by the real training code
    path and this script does not reimplement it."""
    torch.manual_seed(seed)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device).bool()
    active_mask = attention_mask.clone()
    block_idx = model._active_block_idx(active_mask, model.commit_size)
    out = []
    for _ in range(n_samples):
        t = model._sample_active_flow_time(active_mask, block_idx)
        out.append(
            {
                "t_sample_mean": float(t.float().mean().item()),
                "t_sample_min": float(t.float().min().item()),
                "t_sample_max": float(t.float().max().item()),
            }
        )
    return out


def gradient_sanity(model, input_ids, attention_mask, tau_values, device, base_seed):
    """One throwaway backward pass per tau (no optimizer step, no weight
    mutation) to report whether gradients are finite and their rough norm.
    Operates on a detached-and-cloned copy of the model's parameters'
    `.grad` only; never calls `optimizer.step()`."""
    model.zero_grad(set_to_none=True)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device).bool()
    context_mask = torch.zeros_like(attention_mask)
    results = []
    for tau in tau_values:
        model.zero_grad(set_to_none=True)
        torch.manual_seed(base_seed)
        tau_tensor = torch.full(
            (input_ids.shape[0],), float(tau), device=device, dtype=torch.float32
        )
        t_scalar = model._time_reparam.tau_to_t(tau_tensor)
        t_full = t_scalar[:, None].expand(-1, input_ids.shape[1])
        denoiser_inputs = model._prepare_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            context_mask=context_mask,
            t=t_full,
        )
        backbone_output = model._backbone_forward(denoiser_inputs)
        logits = getattr(backbone_output, "logits", backbone_output)
        log_p = model._forward(logits, denoiser_inputs)
        loss_out = model._compute_loss(log_p, denoiser_inputs)
        loss_out.loss.backward()
        E = model.backbone.vocab_embed.embedding
        grad_finite = torch.isfinite(E.grad).all().item() if E.grad is not None else None
        grad_norm = E.grad.norm().item() if E.grad is not None else None
        results.append({"tau": tau, "E_grad_finite": grad_finite, "E_grad_norm": grad_norm})
    model.zero_grad(set_to_none=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-path",
        default=(
            "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
            "blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/"
            "ep0-ba8000-rank0.pt"
        ),
    )
    parser.add_argument(
        "--mlp-checkpoint-path",
        default=(
            "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
            "blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/"
            "ep0-ba8000-rank0.pt"
        ),
    )
    parser.add_argument(
        "--dataset-path",
        default="/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat",
    )
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--num-sequences", type=int, default=16)
    parser.add_argument("--dataset-seed", type=int, default=20261211)
    parser.add_argument("--base-seed", type=int, default=20261211)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    dataset = load_preprocessed_dataset(args.dataset_path)
    generator = torch.Generator().manual_seed(args.dataset_seed)
    indices = torch.randperm(len(dataset), generator=generator)[: args.num_sequences].tolist()
    rows = [dataset[int(i)] for i in indices]
    input_ids = torch.stack([row["input_ids"] for row in rows]).long()
    attention_mask = torch.stack([row["attention_mask"] for row in rows]).bool()

    payload: dict[str, Any] = {
        "dataset_path": args.dataset_path,
        "num_sequences": args.num_sequences,
        "taus": TAUS,
    }

    # 1. Freshly-initialized shared_linear model (hypothesis-only regime).
    init_model = build_lm1b_blockflow_model(
        tokenizer,
        hidden_size=256,
        num_layers=8,
        n_heads=8,
        continuous_embedding_type="shared_linear",
    )
    init_model.eval()
    payload["init_shared_linear"] = measure_one_model(
        init_model, input_ids, attention_mask, TAUS, args.base_seed, device,
        label="init_shared_linear_untrained",
    )
    payload["init_shared_linear_gradient_sanity"] = gradient_sanity(
        init_model, input_ids, attention_mask, [0.1, 0.5, 0.9], device, args.base_seed
    )

    # 2. Real 8k shared_linear checkpoint.
    ckpt_model, ckpt_meta = load_blockflow_checkpoint(
        args.checkpoint_path, tokenizer, device,
        hidden_size=256, num_layers=8, n_heads=8,
        continuous_embedding_type="shared_linear",
    )
    assert not ckpt_meta["missing_keys"], ckpt_meta["missing_keys"]
    assert not ckpt_meta["unexpected_keys"], ckpt_meta["unexpected_keys"]
    payload["checkpoint_8k_shared_linear_metadata"] = ckpt_meta
    payload["checkpoint_8k_shared_linear"] = measure_one_model(
        ckpt_model, input_ids, attention_mask, TAUS, args.base_seed, device,
        label="checkpoint_8k_shared_linear",
    )
    payload["checkpoint_8k_shared_linear_gradient_sanity"] = gradient_sanity(
        ckpt_model, input_ids, attention_mask, [0.1, 0.5, 0.9], device, args.base_seed
    )
    payload["realistic_training_time_samples_shared_linear"] = measure_realistic_training_times(
        ckpt_model, input_ids, attention_mask, device
    )

    # 3. P3 MLP 8k checkpoint for context (architecturally different
    # continuous-embedding module; comparisons are suggestive, not a strict
    # apples-to-apples -- the MLP output is NOT a raw matmul against E).
    try:
        mlp_model, mlp_meta = load_blockflow_checkpoint(
            args.mlp_checkpoint_path, tokenizer, device,
            hidden_size=256, num_layers=8, n_heads=8,
            continuous_embedding_type="mlp",
        )
        assert not mlp_meta["missing_keys"], mlp_meta["missing_keys"]
        assert not mlp_meta["unexpected_keys"], mlp_meta["unexpected_keys"]
        payload["checkpoint_8k_mlp_metadata"] = mlp_meta
        # Note: _embed_continuous for mlp mode calls the ContinuousEmbedding
        # MLP, not a bare matmul -- "active_embed_z_at_E" label is reused for
        # schema consistency but is the MLP's output, not z@E.
        payload["checkpoint_8k_mlp_context"] = measure_one_model(
            mlp_model, input_ids, attention_mask, TAUS, args.base_seed, device,
            label="checkpoint_8k_mlp_context_NOT_literally_z_at_E",
        )
    except Exception as exc:  # noqa: BLE001
        payload["checkpoint_8k_mlp_context_error"] = repr(exc)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote results to {output_path}")


if __name__ == "__main__":
    main()
