#!/usr/bin/env python
"""P5 Part B: matched denoising diagnostic by (physical) flow time, comparing
the exact Gaussian-only analytical posterior against the P3 MLP-input and P4
shared-linear-input models' own posteriors -- on the IDENTICAL `z_tau`/masks
per tau (one `_prepare_inputs()` call per tau per model; reuses
`scripts/eval/gaussian_evidence_channel.py`'s already-verified-correct
`run_channel_vs_model_at_tau`, not a reimplementation).

For a fixed tau and fixed `base_seed`, `run_channel_vs_model_at_tau` rebuilds
the SAME `z_tau` deterministically (via `torch.manual_seed(base_seed)` before
drawing the Gaussian noise) regardless of which model is passed in -- so
calling it once per model at the same (tau, base_seed) is the correct way to
compare independent `nn.Module`s on identical synthetic observations, NOT a
double-`_prepare_inputs()` bug (that bug would be calling it *twice for the
same model* with different random draws and conflating the results; this
script never does that -- each call here is for a different model, and the
per-call channel posterior/channel diagnostics -- which don't depend on which
model is passed -- are cross-checked across all three models at each tau to
confirm z_tau truly matches, see `sanity_channel_matches_across_models`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from scripts.eval.gaussian_evidence_channel import run_channel_vs_model_at_tau
from scripts.eval.generate_samples_blockflow import (
    build_lm1b_blockflow_model,
    load_blockflow_checkpoint,
)
from src.datasets.preprocessed_dataset import load_preprocessed_dataset

DEFAULT_TAUS = [0.1, 0.3, 0.5, 0.7, 0.9]


def sanity_channel_matches_across_models(results_by_label: dict[str, Any]) -> bool:
    """The channel (Gaussian-only) diagnostics don't depend on which model
    was passed to `run_channel_vs_model_at_tau` -- only on `z_tau`, which is
    deterministically rebuilt from the same `base_seed` each call. If this
    doesn't match exactly across models at the same tau, something is wrong
    (RNG not actually reset consistently)."""
    labels = list(results_by_label.keys())
    if len(labels) < 2:
        return True
    reference = results_by_label[labels[0]]
    for label in labels[1:]:
        other = results_by_label[label]
        for ref_r, other_r in zip(reference, other):
            if ref_r.channel.as_dict() != other_r.channel.as_dict():
                return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-linear-checkpoint-path",
        default=(
            "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
            "blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/"
            "ep0-ba8000-rank0.pt"
        ),
    )
    parser.add_argument(
        "--mlp-8k-checkpoint-path",
        default=(
            "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
            "blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/"
            "ep0-ba8000-rank0.pt"
        ),
    )
    parser.add_argument(
        "--mlp-24k-checkpoint-path",
        default=(
            "/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/"
            "blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/"
            "ep0-ba24000-rank0.pt"
        ),
    )
    parser.add_argument(
        "--dataset-path",
        default="/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat",
    )
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--num-sequences", type=int, default=32)
    parser.add_argument("--dataset-seed", type=int, default=20261211)
    parser.add_argument("--base-seed", type=int, default=20261211)
    parser.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--variant",
        choices=["force_full_active", "realistic_block"],
        default="force_full_active",
    )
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

    model_specs = [
        ("mlp_8k", args.mlp_8k_checkpoint_path, "mlp"),
        ("shared_linear_8k", args.shared_linear_checkpoint_path, "shared_linear"),
        ("mlp_24k_context_NOT_step_matched", args.mlp_24k_checkpoint_path, "mlp"),
    ]

    results_by_label: dict[str, Any] = {}
    metadata_by_label: dict[str, Any] = {}
    for label, ckpt_path, embed_type in model_specs:
        try:
            model, meta = load_blockflow_checkpoint(
                ckpt_path, tokenizer, device,
                hidden_size=256, num_layers=8, n_heads=8,
                continuous_embedding_type=embed_type,
            )
            assert not meta["missing_keys"], f"{label}: missing={meta['missing_keys']}"
            assert not meta["unexpected_keys"], f"{label}: unexpected={meta['unexpected_keys']}"
        except Exception as exc:  # noqa: BLE001
            metadata_by_label[label] = {"load_error": repr(exc)}
            continue
        metadata_by_label[label] = meta
        per_tau_results = []
        for tau in args.taus:
            result = run_channel_vs_model_at_tau(
                model=model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                tau=tau,
                base_seed=args.base_seed,
                device=device,
                skip_model_posterior=False,
                force_full_active=(args.variant == "force_full_active"),
            )
            per_tau_results.append(result)
        results_by_label[label] = per_tau_results

    channel_matches = sanity_channel_matches_across_models(results_by_label)

    comparison_table = []
    for i, tau in enumerate(args.taus):
        row: dict[str, Any] = {"tau": tau}
        channel_recorded = False
        for label in results_by_label:
            r = results_by_label[label][i]
            if not channel_recorded:
                row["t_mapped"] = r.t_mapped
                row["channel"] = r.channel.as_dict()
                channel_recorded = True
            row[label] = r.model.as_dict() if r.model is not None else "NOT RUN"
        comparison_table.append(row)

    payload = {
        "dataset_path": args.dataset_path,
        "num_sequences": args.num_sequences,
        "dataset_seed": args.dataset_seed,
        "base_seed": args.base_seed,
        "variant": args.variant,
        "taus": args.taus,
        "model_metadata": metadata_by_label,
        "sanity_channel_matches_across_models": channel_matches,
        "comparison_by_tau": comparison_table,
        "revelation_round_grouping": (
            "NOT APPLICABLE: this is a teacher-forced, single-fixed-tau "
            "evaluation (every valid position scored once at one global tau "
            "per call, per the force_full_active/realistic_block variants "
            "already defined in gaussian_evidence_channel.py). Teacher "
            "forcing has no notion of 'early/middle/late revelation round' -- "
            "that concept only exists in the free-running multi-round "
            "generation loop (P4-0B's trajectory diagnostic already covers "
            "early/middle/late rounds separately, under free-running "
            "sampling, not teacher-forced denoising). Reporting this "
            "explicitly rather than fabricating a grouping here."
        ),
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote results to {output_path}")
    print(f"sanity_channel_matches_across_models: {channel_matches}")


if __name__ == "__main__":
    main()
