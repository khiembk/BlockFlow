#!/usr/bin/env python
"""P6-1: gradient-ratio + Euler-trajectory-vs-training-interpolant diagnostics
comparing shared_linear vs shared_linear_normalized. No training; one
throwaway backward pass per gradient-ratio probe (no optimizer step).
Reuses `scripts/eval/trajectory_diagnostics.py`'s existing external-wrapping
hook (unmodified `src/denoiser/blockflow.py`) and
`scripts/eval/gaussian_evidence_channel.py`'s `force_full_active_revelation`/
`_prepare_inputs` pattern -- no second loader, no reimplemented interpolant.
"""
from __future__ import annotations

import json
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/home.na1/ad.wsu.edu/khiem.tran/pvt/BlockFlow")

from scripts.eval.gaussian_evidence_channel import force_full_active_revelation
from scripts.eval.generate_samples_blockflow import load_blockflow_checkpoint
from scripts.eval.trajectory_diagnostics import TrajectoryLog, install_trajectory_diagnostics
from src.datasets.preprocessed_dataset import load_preprocessed_dataset

DEVICE = torch.device("cuda:0")
DATASET_PATH = "/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat"


def load_batch(num_sequences: int, seed: int):
    dataset = load_preprocessed_dataset(DATASET_PATH)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_sequences].tolist()
    rows = [dataset[int(i)] for i in indices]
    input_ids = torch.stack([row["input_ids"] for row in rows]).long().to(DEVICE)
    attention_mask = torch.stack([row["attention_mask"] for row in rows]).bool().to(DEVICE)
    return input_ids, attention_mask


def gradient_ratio_probe(model, input_ids, attention_mask, tau):
    model.zero_grad(set_to_none=True)
    tau_tensor = torch.full((input_ids.shape[0],), float(tau), device=DEVICE)
    t_scalar = model._time_reparam.tau_to_t(tau_tensor)
    t_full = t_scalar[:, None].expand(-1, input_ids.shape[1])
    context_mask = torch.zeros_like(attention_mask)
    with force_full_active_revelation(model):
        out = model.forward(
            input_ids=input_ids, attention_mask=attention_mask,
            context_mask=context_mask, t=t_full, compute_loss=True,
        )
    out.loss.backward()
    embed_grad_norm = model.backbone.vocab_embed.embedding.grad.norm().item()
    block0_grad_norm = torch.cat(
        [p.grad.flatten() for p in model.backbone.blocks[0].parameters() if p.grad is not None]
    ).norm().item()
    ratio = embed_grad_norm / (block0_grad_norm + 1e-12)
    loss_val = out.loss.item()
    model.zero_grad(set_to_none=True)
    return {"tau": tau, "t_mapped": float(t_scalar[0].item()), "loss": loss_val,
            "embed_grad_norm": embed_grad_norm, "block0_grad_norm": block0_grad_norm,
            "embed_to_block0_ratio": ratio}


def embed_stats(model, z, t):
    with torch.no_grad():
        h = model.backbone._embed_continuous(z, t)
    flat = h.reshape(-1, h.shape[-1]) if h.dim() == 3 else h.reshape(-1)
    return {"mean": flat.mean().item(), "std": flat.std().item(),
            "rms": flat.pow(2).mean().sqrt().item(), "l2_per_row": flat.norm(dim=-1).mean().item()}


def trajectory_vs_interpolant(model, input_ids, attention_mask, label):
    log = TrajectoryLog()
    with install_trajectory_diagnostics(model, log, rounds_to_record={0}):
        with torch.no_grad():
            model.generate(inputs=input_ids[:1, :32], max_new_tokens=16, num_flow_steps=8, do_sample=True)
    results = []
    for rec in log.records:
        t_cur = torch.tensor([rec.t_cur], device=DEVICE)
        z_fake = torch.randn(1, 1, model.vocab_size, device=DEVICE) * 0  # placeholder shape probe only
        # Build a FRESH training interpolant at the matching physical t for comparison.
        tau_eq = torch.full((input_ids.shape[0],), 0.5, device=DEVICE)  # tau is irrelevant here; we force t directly
        t_full = torch.full((input_ids.shape[0], input_ids.shape[1]), rec.t_cur, device=DEVICE)
        context_mask = torch.zeros_like(attention_mask)
        with force_full_active_revelation(model):
            denoiser_inputs = model._prepare_inputs(
                input_ids=input_ids, attention_mask=attention_mask,
                context_mask=context_mask, t=t_full,
            )
        interp_stats = embed_stats(model, denoiser_inputs.continuous_states, denoiser_inputs.t)
        interp_z_norm = denoiser_inputs.continuous_states[
            0, denoiser_inputs.active_mask[0]
        ].norm(dim=-1).mean().item() if denoiser_inputs.active_mask is not None else float("nan")
        results.append({
            "round": rec.round_idx, "step": rec.step, "t_cur": rec.t_cur,
            "solver_z_norm_mean": rec.z_norm_mean,
            "interpolant_z_norm_mean": interp_z_norm,
            "interpolant_embed_rms": interp_stats["rms"],
            "interpolant_embed_l2_per_row": interp_stats["l2_per_row"],
        })
    return {"label": label, "per_step": results}


def main():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    input_ids, attention_mask = load_batch(num_sequences=8, seed=777)

    out = {}

    # Part 1: gradient-ratio, 8k unnormalized (shared_linear) and 16k normalized.
    for label, ckpt, embed_type in [
        ("unnormalized_8k", "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/ep0-ba8000-rank0.pt", "shared_linear"),
        ("normalized_16k", "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p5_armC_normalized_8kto16k/checkpoints/ep0-ba16000-rank0.pt", "shared_linear_normalized"),
    ]:
        model, meta = load_blockflow_checkpoint(ckpt, tokenizer, DEVICE, hidden_size=256, num_layers=8, n_heads=8, continuous_embedding_type=embed_type)
        assert not meta["missing_keys"] and not meta["unexpected_keys"], (label, meta)
        model.train()
        probes = [gradient_ratio_probe(model, input_ids, attention_mask, tau) for tau in [0.1, 0.9]]
        out[f"gradient_ratio_{label}"] = probes
        model.eval()
        traj = trajectory_vs_interpolant(model, input_ids, attention_mask, label)
        out[f"trajectory_{label}"] = traj
        print(label, "done, missing/unexpected empty")
        del model
        torch.cuda.empty_cache()

    print(json.dumps(out, indent=2, default=str))
    with open("/tmp/p6_1_gradient_and_trajectory.json", "w") as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    main()
