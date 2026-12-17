#!/usr/bin/env python
"""P11 Sec 1: quick check before scaling -- on the FROZEN P9 100k checkpoint
and a fixed held-out batch, compares denoising CE with CORRECT vs.
BATCH-SHUFFLED clean context at fixed FLM progress tau in {0.01, 0.5}, and
separately verifies whether vocab_embed/output_layer are actually tied.

Read-only diagnostic: no training, no new mechanism, no change to P9's
`SetFlow._prepare_inputs`/`generate` behavior. Replicates that method's own
tensor construction inline (reusing the same helpers:
`sample_singleton_order`, `build_dual_copy_keep_mask`, `TimeReparam.
tau_to_t`) so the fixed-tau and shuffled-context conditions can be injected
without touching `src/denoiser/setflow.py`.

"Shuffle context across examples while preserving BOS, reveal order/
positions, target and Gaussian noise": the CLEAN half of the dual-copy
input (`clean_h`, derived from `clean_ids` -- rank 0 is always BOS/CLS
regardless of example, so preserving it is automatic) is replaced with a
cyclic-shifted (by 1, a fixed-point-free derangement for batch_size>1)
version across the BATCH dimension; the noisy half (`z`, hence `labels`,
`tau`/`t_phys`, `position_ids`, `tokens_mask`) stays attached to each
example's own data throughout. A model that genuinely uses context should
show substantially higher CE in the shuffled condition; one that doesn't
should show little difference.
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

from scripts.eval.generate_samples_setflow import load_setflow_checkpoint
from src.denoiser.setflow_order import build_dual_copy_keep_mask, sample_singleton_order


def build_fixed_batch(dataset_path: str, batch_size: int, seed: int) -> torch.LongTensor:
    ds = load_from_disk(dataset_path)
    import random

    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds)), batch_size)
    rows = [ds[int(i)]["input_ids"] for i in idxs]
    if hasattr(rows[0], "tolist"):
        rows = [r.tolist() for r in rows]
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def compute_ce_at_fixed_tau(
    model,
    input_ids: torch.LongTensor,
    tau_value: float,
    shuffle_context: bool,
    order_seed: int,
    noise_seed: int,
    device: torch.device,
) -> dict:
    batch_size, length = input_ids.shape
    input_ids = input_ids.to(device)

    torch.manual_seed(order_seed)
    perm, _T = sample_singleton_order(batch_size, length, model.order_schedule, device)
    clean_ids = torch.gather(input_ids, dim=-1, index=perm)
    labels = clean_ids[:, 1:]
    num_targets = length - 1

    tau = torch.full(
        (batch_size, num_targets), float(tau_value), device=device, dtype=torch.float32
    )
    t_phys = model._time_reparam.tau_to_t(tau).float()

    torch.manual_seed(noise_seed)
    z = torch.randn(
        batch_size, num_targets, model.vocab_size, device=device, dtype=torch.float32
    )
    z.mul_(1.0 - t_phys[..., None])
    z.scatter_add_(-1, labels[..., None], t_phys[..., None])

    clean_h = model.backbone.vocab_embed(clean_ids)  # (B, L, d)
    if shuffle_context:
        # Fixed-point-free derangement across the batch (cyclic shift by 1) --
        # every example's clean context now belongs to a DIFFERENT example,
        # while z/labels/tau/position_ids below stay attached to the
        # original example index.
        assert batch_size > 1, "context shuffle requires batch_size > 1"
        clean_h = torch.roll(clean_h, shifts=1, dims=0)
    noisy_h = z @ model.backbone.vocab_embed.embedding
    inputs_embeds = torch.cat([clean_h, noisy_h], dim=1)

    position_ids = torch.cat([perm, perm[:, 1:]], dim=1)
    network_time = torch.cat(
        [torch.ones(batch_size, length, device=device, dtype=torch.float32), tau], dim=1
    )
    keep = build_dual_copy_keep_mask(length, device=device)
    attn_mask_float = model._preprocess_attention_mask(
        keep[None, None, :, :], dtype=torch.float32
    )

    h, cond = model.backbone.run_mixed_hidden(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        network_time=network_time,
        attention_mask=attn_mask_float,
    )
    logits = model.backbone.output_layer(h[:, length:], cond[:, length:])
    log_probs = logits.float().log_softmax(-1)
    log_p_theta = torch.gather(log_probs, dim=-1, index=labels[..., None]).squeeze(-1)
    nll = -log_p_theta  # (B, M)
    return {
        "mean_nll": float(nll.mean().item()),
        "per_example_mean_nll": nll.mean(dim=-1).tolist(),
    }


def check_tied_embeddings(model) -> dict:
    vocab_embed_param = model.backbone.vocab_embed.embedding
    output_weight = model.backbone.output_layer.linear.weight
    same_storage = vocab_embed_param.data_ptr() == output_weight.data_ptr()
    same_shape = tuple(vocab_embed_param.shape) == tuple(output_weight.shape)
    configured_tie = getattr(model.backbone, "tie_word_embeddings", None)
    allclose = (
        bool(torch.allclose(vocab_embed_param, output_weight))
        if same_shape
        else False
    )
    return {
        "configured_tie_word_embeddings": configured_tie,
        "same_underlying_storage": same_storage,
        "same_shape": same_shape,
        "values_allclose": allclose,
        "vocab_embed_shape": list(vocab_embed_param.shape),
        "output_weight_shape": list(output_weight.shape),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batch-seed", type=int, default=20261217)
    parser.add_argument("--order-seed", type=int, default=1)
    parser.add_argument("--noise-seed", type=int, default=2)
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    model, metadata = load_setflow_checkpoint(
        args.checkpoint_path, args.config_path, tokenizer, device
    )
    model.eval()

    input_ids = build_fixed_batch(args.dataset_path, args.batch_size, args.batch_seed)

    results = {"checkpoint_metadata": metadata, "batch_size": args.batch_size}
    for tau_value in (0.01, 0.5):
        correct = compute_ce_at_fixed_tau(
            model, input_ids, tau_value, shuffle_context=False,
            order_seed=args.order_seed, noise_seed=args.noise_seed, device=device,
        )
        shuffled = compute_ce_at_fixed_tau(
            model, input_ids, tau_value, shuffle_context=True,
            order_seed=args.order_seed, noise_seed=args.noise_seed, device=device,
        )
        results[f"tau_{tau_value}"] = {
            "correct_context_mean_nll": correct["mean_nll"],
            "shuffled_context_mean_nll": shuffled["mean_nll"],
            "nll_increase_from_shuffling": shuffled["mean_nll"] - correct["mean_nll"],
        }
        print(
            f"tau={tau_value}: correct={correct['mean_nll']:.4f} "
            f"shuffled={shuffled['mean_nll']:.4f} "
            f"delta={shuffled['mean_nll'] - correct['mean_nll']:.4f}"
        )

    results["tied_embeddings_check"] = check_tied_embeddings(model)
    print(json.dumps(results["tied_embeddings_check"], indent=2))

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
