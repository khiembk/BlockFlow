#!/usr/bin/env python
"""Generates unconditional samples from a trained `SetFlow` composer
checkpoint (BlockFlow P9). Strictly config-driven: the model architecture,
order schedule, and time representation are all read from the checkpoint's
own saved resolved Hydra config, never hardcoded or re-derived from CLI
flags -- see Sec 7 gate 7's explicit complaint about the older
`generate_samples_blockflow.py` evaluator's hardcoded construction.
"""
import argparse
import json
import time
from pathlib import Path

import hydra.utils
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from scripts.eval.generate_samples_blockflow import (
    load_composer_checkpoint_into_model,
)
from scripts.eval.token_diversity import token_diversity_diagnostics
from scripts.utils import register_useful_resolvers
from src.denoiser.setflow import SetFlow

register_useful_resolvers()


def build_setflow_model_from_config(config_path: str, tokenizer) -> SetFlow:
    cfg = OmegaConf.load(config_path)
    model_config = hydra.utils.instantiate(cfg.model.config, _recursive_=False)
    return SetFlow(model_config, tokenizer=tokenizer)


def load_setflow_checkpoint(
    checkpoint_path: str,
    config_path: str,
    tokenizer,
    device: torch.device,
) -> tuple[SetFlow, dict]:
    model = build_setflow_model_from_config(config_path, tokenizer)
    model, missing, unexpected, ckpt = load_composer_checkpoint_into_model(
        model, checkpoint_path
    )
    if missing or unexpected:
        raise ValueError(
            f"SetFlow checkpoint did not load cleanly against the resolved "
            f"config at {config_path!r} -- missing={missing} "
            f"unexpected={unexpected}. Refusing to silently proceed with a "
            f"mismatched config/checkpoint pair."
        )
    model.eval()
    model = model.to(device)

    timestamp = ckpt["state"].get("timestamp", {})
    batch = None
    if hasattr(timestamp, "batch"):
        batch = (
            int(timestamp.batch.value)
            if hasattr(timestamp.batch, "value")
            else int(timestamp.batch)
        )
    metadata = {
        "checkpoint_path": str(checkpoint_path),
        "config_path": str(config_path),
        "checkpoint_mtime": Path(checkpoint_path).stat().st_mtime,
        "batch": batch,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
    return model, metadata


def generate_samples_setflow(
    model: SetFlow,
    tokenizer,
    num_samples: int,
    base_seed: int,
    planner: str,
    num_flow_steps: int,
    device: torch.device,
) -> tuple[list[dict], float]:
    """Returns `(per_attempt_records, elapsed_seconds)`. Each record carries
    the FULL raw 128-id canvas (incl. BOS), the decoded text, nfe, and
    reveal-order info -- raw ids are retained for every attempt (even empty
    decodes), per the audit's own standard (don't discard per-sample raw ids)."""
    records = []
    t0 = time.time()
    for i in range(num_samples):
        seed = base_seed + i
        seq = model.generate(
            batch_size=1,
            device=str(device),
            base_seed=seed,
            schedule_seed=seed + 10_000_000,  # kept distinct from candidate RNG
            planner=planner,
            num_flow_steps=num_flow_steps,
            return_dict_in_generate=True,
        )
        raw_ids = seq.sequences[0].tolist()
        continuation_ids = raw_ids[1:]
        text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
        diagnostics = token_diversity_diagnostics(
            raw_full_ids=raw_ids,
            seed_len=1,
            special_ids={tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id},
        )
        records.append(
            {
                "seed": seed,
                "raw_full_ids": raw_ids,
                "decoded_text": text,
                "nfe": seq.nfe,
                "num_rounds": seq.num_rounds,
                "diagnostics": diagnostics,
            }
        )
    elapsed = time.time() - t0
    return records, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--base-seed", type=int, default=1234)
    parser.add_argument("--num-flow-steps", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=127)
    parser.add_argument("--fixed-length", action="store_true", default=True)
    parser.add_argument(
        "--planner", default="ranked_first_hitting_grid",
        choices=["ranked_first_hitting_grid", "singleton_replay"],
    )
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    model, metadata = load_setflow_checkpoint(
        args.checkpoint_path, args.config_path, tokenizer, device
    )

    records, elapsed = generate_samples_setflow(
        model,
        tokenizer,
        num_samples=args.num_samples,
        base_seed=args.base_seed,
        planner=args.planner,
        num_flow_steps=args.num_flow_steps,
        device=device,
    )

    samples = [r["decoded_text"] for r in records]
    num_empty = sum(1 for s in samples if not s.strip())
    metadata.update(
        {
            "num_samples_requested": args.num_samples,
            "num_samples_attempted": len(records),
            "num_empty_decoded": num_empty,
            "planner": args.planner,
            "num_flow_steps": args.num_flow_steps,
            "base_seed": args.base_seed,
            "generation_wall_clock_seconds": elapsed,
            "mean_nfe": sum(r["nfe"] for r in records) / len(records) if records else None,
        }
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"samples": samples, "records": records, "metadata": metadata}, indent=2)
    )
    print(f"Wrote {len(records)} samples to {output_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
