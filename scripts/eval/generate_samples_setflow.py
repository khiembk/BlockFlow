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
import multiprocessing as mp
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
from scripts.utils import maybe_add_missing_special_tokens, register_useful_resolvers
from src.denoiser.setflow import SetFlow, _build_time_grid

register_useful_resolvers()


def build_setflow_model_from_config(config_path: str, tokenizer) -> SetFlow:
    cfg = OmegaConf.load(config_path)
    model_config = hydra.utils.instantiate(cfg.model.config, _recursive_=False)
    return SetFlow(model_config, tokenizer=tokenizer)


def resolve_tokenizer_name(explicit_tokenizer: str | None, config_path: str) -> str:
    """P13: the model architecture/order-schedule/time-representation are
    already strictly config-driven (this file's own docstring) -- the
    tokenizer used to be the one exception, defaulting to
    'bert-base-uncased' regardless of the run's actual tokenizer (a silent-
    wrong-vocabulary-decode risk, the same bug class as the MAUVE
    reference-builder bug fixed earlier this project). If the caller didn't
    pass `--tokenizer` explicitly, resolve it from the checkpoint's own
    saved resolved Hydra config instead of guessing."""
    if explicit_tokenizer is not None:
        return explicit_tokenizer
    cfg = OmegaConf.load(config_path)
    return cfg.tokenizer.pretrained_model_name_or_path


def resolve_and_validate_tokenizer(tokenizer_name: str, config_path: str):
    """P13a: training loads its tokenizer via
    `maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained(...))`
    (`scripts/composer_scripts/train_discrete_denoiser.py`), which for
    GPT-2 grows the effective vocabulary from 50257 to 50258 (registering
    `<|fim_middle|>` as `mask_token_id=50257`) -- raw, unregistered
    `AutoTokenizer.from_pretrained("gpt2")` silently DROPS id 50257 when
    decoding (`tokenizer.decode([50257]) == ""`, no error), which would
    silently corrupt any generated sample containing that id. Every eval
    entry point must apply the SAME registration the training run used,
    not a bare tokenizer load.

    Returns `(tokenizer, model_special_ids)` where `model_special_ids` is
    the checkpoint's own ACTUAL resolved special-id set -- `SetFlowConfig`
    (src/denoiser/setflow.py) overrides bos/eos from cls_token_id/
    sep_token_id for BERT-family tokenizers (so the model's real
    bos_token_id/eos_token_id are 101/102, not `tokenization_config`'s own
    pre-override generic resolution of 102/102) -- so this instantiates
    the actual `SetFlowConfig` from the saved config (cheap: no weights, no
    GPU) rather than reading the raw `tokenization_config` dict directly,
    to validate against the TRUE operative ids the model uses, not an
    intermediate value. The freshly-registered tokenizer is asserted to
    agree with it exactly (vocab size + every special id), so a stale/
    mismatched tokenizer argument fails loudly here rather than silently
    mis-decoding downstream.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer = maybe_add_missing_special_tokens(tokenizer)

    cfg = OmegaConf.load(config_path)
    model_config = hydra.utils.instantiate(cfg.model.config, _recursive_=False)
    model_special_ids = {
        "vocab_size": model_config.vocab_size,
        "bos_token_id": model_config.bos_token_id,
        "eos_token_id": model_config.eos_token_id,
        "pad_token_id": model_config.pad_token_id,
        "mask_token_id": model_config.mask_token_id,
    }

    mismatches = []
    if len(tokenizer) != model_special_ids["vocab_size"]:
        mismatches.append(
            f"vocab_size: eval tokenizer len(tokenizer)={len(tokenizer)} != "
            f"checkpoint's resolved model vocab_size="
            f"{model_special_ids['vocab_size']}"
        )
    for key in ("bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id"):
        eval_value = getattr(tokenizer, key, None)
        saved_value = model_special_ids.get(key)
        # bos/eos are resolved through SetFlowConfig's own cls/sep-aware
        # priority (src/denoiser/setflow.py), not read directly off the
        # tokenizer -- a plain tokenizer attribute won't match for
        # BERT-family runs (tokenizer.bos_token_id is the generic
        # (cls==sep)-aliased value, not SetFlowConfig's cls-preferring
        # 101). Compare the tokenizer's own cls/sep-aware resolution
        # instead, mirroring SetFlowConfig's exact priority.
        if key in ("bos_token_id", "eos_token_id"):
            cls_id = getattr(tokenizer, "cls_token_id", None)
            sep_id = getattr(tokenizer, "sep_token_id", None)
            if cls_id is not None and sep_id is not None:
                eval_value = cls_id if key == "bos_token_id" else sep_id
        if eval_value != saved_value:
            mismatches.append(
                f"{key}: eval tokenizer={eval_value!r} != checkpoint's "
                f"resolved model={saved_value!r}"
            )
    if mismatches:
        raise ValueError(
            f"Resolved tokenizer {tokenizer_name!r} does not match the "
            f"checkpoint's own resolved model config at {config_path!r} "
            f"-- refusing to decode with a mismatched tokenizer (this is "
            f"exactly the silent-wrong-vocabulary-decode failure mode this "
            f"check exists to catch): " + "; ".join(mismatches)
        )
    return tokenizer, model_special_ids


def resolve_special_ids(tokenizer) -> set[int]:
    """BERT-family tokenizers' genuine start/delimiter distinction lives in
    cls_token_id/sep_token_id (bos_token_id/eos_token_id are None on a raw,
    unprocessed BERT tokenizer). GPT-2-family tokenizers have no cls/sep at
    all, but DO have a real bos_token_id/eos_token_id (both 50256) -- prefer
    cls/sep when the tokenizer actually has that distinction, else fall
    back to bos/eos. Mirrors `SetFlowConfig`'s own bos/eos resolution
    priority (src/denoiser/setflow.py). P13a: also includes mask_token_id
    (and any other registered special id) -- a generated MASK id is just as
    much a "special token that leaked into output" as a stray BOS/EOS/PAD
    would be, and must be visible in diagnostics, not silently folded into
    "just another vocabulary token"."""
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if cls_id is not None and sep_id is not None:
        ids = {cls_id, sep_id}
    else:
        ids = {
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
        }
    ids.add(getattr(tokenizer, "pad_token_id", None))
    ids.add(getattr(tokenizer, "mask_token_id", None))
    return {i for i in ids if i is not None}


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


def _generate_one(
    model: SetFlow,
    tokenizer,
    seed: int,
    planner: str,
    num_flow_steps: int,
    device: torch.device,
    time_schedule: str = "flm_decoding_error",
    mix_alpha: float | None = None,
) -> dict:
    seq = model.generate(
        batch_size=1,
        device=str(device),
        base_seed=seed,
        schedule_seed=seed + 10_000_000,  # kept distinct from candidate RNG
        planner=planner,
        num_flow_steps=num_flow_steps,
        time_schedule=time_schedule,
        mix_alpha=mix_alpha,
        return_dict_in_generate=True,
    )
    raw_ids = seq.sequences[0].tolist()
    continuation_ids = raw_ids[1:]
    # P13a: raw samples must carry every one of the model's canvas
    # positions (including BOS) -- never silently truncated/padded.
    assert len(raw_ids) == model.length, (
        f"generated sequence has {len(raw_ids)} raw ids, expected exactly "
        f"model.length={model.length} (including BOS)."
    )
    text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    diagnostics = token_diversity_diagnostics(
        raw_full_ids=raw_ids,
        seed_len=1,
        special_ids=resolve_special_ids(tokenizer),
    )
    mask_id = getattr(tokenizer, "mask_token_id", None)
    # P13a: MASK ids are never suppressed/resampled/replaced -- just
    # reported, so a model that's still prone to emitting its own mask
    # token (a training artifact, not an eval artifact) is visible rather
    # than hidden by silently patching the output.
    diagnostics["mask_id_fraction_in_continuation"] = (
        (sum(1 for t in continuation_ids if t == mask_id) / len(continuation_ids))
        if mask_id is not None and continuation_ids
        else 0.0
    )
    return {
        "seed": seed,
        "raw_full_ids": raw_ids,
        "decoded_text": text,
        "nfe": seq.nfe,
        "num_rounds": seq.num_rounds,
        "diagnostics": diagnostics,
    }


def generate_samples_setflow(
    model: SetFlow,
    tokenizer,
    num_samples: int,
    base_seed: int,
    planner: str,
    num_flow_steps: int,
    device: torch.device,
    time_schedule: str = "flm_decoding_error",
    mix_alpha: float | None = None,
) -> tuple[list[dict], float]:
    """Returns `(per_attempt_records, elapsed_seconds)`. Each record carries
    the FULL raw 128-id canvas (incl. BOS), the decoded text, nfe, and
    reveal-order info -- raw ids are retained for every attempt (even empty
    decodes), per the audit's own standard (don't discard per-sample raw ids).
    Single-process, sequential -- `SetFlow.generate` only supports
    `batch_size=1` (Sec 6.2's single-sample contract), so this is the
    correctness-reference path; see `generate_samples_setflow_parallel` for
    a faster multi-process version that fans independent single-sample
    `generate()` calls out across one GPU's spare capacity."""
    records = []
    t0 = time.time()
    for i in range(num_samples):
        seed = base_seed + i
        records.append(
            _generate_one(
                model, tokenizer, seed, planner, num_flow_steps, device, time_schedule, mix_alpha
            )
        )
    elapsed = time.time() - t0
    return records, elapsed


def _worker_generate_shard(args: tuple) -> list[dict]:
    (
        checkpoint_path,
        config_path,
        tokenizer_name,
        seeds,
        planner,
        num_flow_steps,
        device_str,
        time_schedule,
        mix_alpha,
    ) = args
    device = torch.device(device_str)
    tokenizer, _ = resolve_and_validate_tokenizer(tokenizer_name, config_path)
    model, _ = load_setflow_checkpoint(checkpoint_path, config_path, tokenizer, device)
    return [
        _generate_one(model, tokenizer, seed, planner, num_flow_steps, device, time_schedule, mix_alpha)
        for seed in seeds
    ]


def generate_samples_setflow_parallel(
    checkpoint_path: str,
    config_path: str,
    tokenizer_name: str,
    num_samples: int,
    base_seed: int,
    planner: str,
    num_flow_steps: int,
    device_str: str,
    num_workers: int,
    time_schedule: str = "flm_decoding_error",
    mix_alpha: float | None = None,
) -> tuple[list[dict], float]:
    """Same output contract as `generate_samples_setflow`, but runs
    `num_workers` independent processes concurrently on the SAME GPU, each
    loading its own copy of the (tiny, ~24M-param) model and generating a
    disjoint shard of the seeds. `SetFlow.generate` is single-sample-only by
    design (Sec 6.2), so this parallelizes ACROSS samples, not within one --
    legitimate given how much GPU memory/compute one copy of this model
    leaves idle (a single `generate()` call uses well under 1GB; a 30-80GB
    GPU can host many concurrent copies). Results are returned in seed
    order regardless of which worker produced them, so output is identical
    to the sequential path up to RNG (each seed's own generation is
    unaffected by how the work was sharded)."""
    seeds = [base_seed + i for i in range(num_samples)]
    num_workers = max(1, min(num_workers, len(seeds)))
    shards = [seeds[i::num_workers] for i in range(num_workers)]
    shards = [s for s in shards if s]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(shards)) as pool:
        shard_results = pool.map(
            _worker_generate_shard,
            [
                (
                    checkpoint_path,
                    config_path,
                    tokenizer_name,
                    shard,
                    planner,
                    num_flow_steps,
                    device_str,
                    time_schedule,
                    mix_alpha,
                )
                for shard in shards
            ],
        )
    elapsed = time.time() - t0
    records = [r for shard in shard_results for r in shard]
    records.sort(key=lambda r: r["seed"])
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
    parser.add_argument(
        "--time-schedule", default="uniform_physical",
        choices=[
            "flm_decoding_error",
            "uniform_physical",
            "early16_late32",
            "early32_late16",
            "mixed_physical_flm",
        ],
        help="Inference-time-only choice (no model/training change either "
        "way): 'uniform_physical' (default as of the P11 ablation -- see "
        "docs/blockflow_p11_150m_scaling_results.md -- placed Euler steps "
        "uniformly in raw physical time t, network conditioning is still "
        "the correct tau for each t via TimeReparam.t_to_tau, and it beat "
        "'flm_decoding_error' on GenPPL/MAUVE at the standard 16-step eval "
        "budget across every checkpoint tested) vs. 'flm_decoding_error' "
        "(places Euler steps uniformly in tau and maps through the FLM "
        "reparam -- matches training's own tau-sampling convention, but "
        "scored worse at inference in that same ablation) vs. the P12a "
        "diagnostic grids 'early16_late32' (18 steps: A's early region + "
        "B's late region) / 'early32_late16' (30 steps: B's early region + "
        "A's late region) -- see docs/euler_grid_regression_diagnostic.md -- "
        "vs. 'mixed_physical_flm' (P12, requires --mix-alpha in [0,1]: "
        "places steps uniformly in (1-alpha)*t + alpha*tau(t) space, a "
        "convex combination of uniform_physical (alpha=0) and "
        "flm_decoding_error (alpha=1) step PLACEMENT -- conditioning is "
        "always the original t_to_tau(t) regardless of alpha) -- see "
        "docs/p12_mixed_schedule_results.md. The two P12a grids ignore "
        "--num-flow-steps (fixed-shape); mixed_physical_flm honors it.",
    )
    parser.add_argument(
        "--mix-alpha", type=float, default=None,
        help="Required when --time-schedule=mixed_physical_flm, must be in "
        "[0, 1]. Ignored for every other schedule.",
    )
    parser.add_argument(
        "--tokenizer", default=None,
        help="Defaults to the checkpoint's own saved resolved Hydra config's "
        "tokenizer.pretrained_model_name_or_path (P13) -- only pass this "
        "explicitly to deliberately decode with a DIFFERENT tokenizer than "
        "the one the checkpoint was trained with.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--num-workers", type=int, default=1,
        help="Run this many independent generation processes concurrently on "
        "the same GPU (SetFlow.generate is single-sample-only, so this "
        "parallelizes ACROSS samples, not within one). 1 = sequential "
        "reference path, unchanged.",
    )
    args = parser.parse_args()
    if args.time_schedule == "mixed_physical_flm" and args.mix_alpha is None:
        parser.error("--mix-alpha is required when --time-schedule=mixed_physical_flm")
    if args.mix_alpha is not None and not (0.0 <= args.mix_alpha <= 1.0):
        parser.error(f"--mix-alpha must be in [0, 1], got {args.mix_alpha}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer_name = resolve_tokenizer_name(args.tokenizer, args.config_path)
    tokenizer, model_special_ids = resolve_and_validate_tokenizer(
        tokenizer_name, args.config_path
    )

    if args.num_workers > 1:
        records, elapsed = generate_samples_setflow_parallel(
            checkpoint_path=args.checkpoint_path,
            config_path=args.config_path,
            tokenizer_name=tokenizer_name,
            num_samples=args.num_samples,
            base_seed=args.base_seed,
            planner=args.planner,
            num_flow_steps=args.num_flow_steps,
            device_str=str(device),
            num_workers=args.num_workers,
            time_schedule=args.time_schedule,
            mix_alpha=args.mix_alpha,
        )
        model, metadata = load_setflow_checkpoint(
            args.checkpoint_path, args.config_path, tokenizer, device
        )
    else:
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
            time_schedule=args.time_schedule,
            mix_alpha=args.mix_alpha,
        )

    samples = [r["decoded_text"] for r in records]
    num_empty = sum(1 for s in samples if not s.strip())
    # Resolve the ACTUAL grid used (the two P12a diagnostic schedules are
    # fixed-shape and override whatever --num-flow-steps was requested; see
    # SetFlow._build_time_grid) -- single source of truth, not a hardcoded
    # lookup, so this also covers "mixed_physical_flm" (which honors
    # --num-flow-steps but whose grid is alpha-dependent) automatically.
    t_grid, u_grid = _build_time_grid(
        model._time_reparam, args.time_schedule, args.num_flow_steps, device,
        mix_alpha=args.mix_alpha,
    )
    effective_num_flow_steps = len(t_grid) - 1
    metadata.update(
        {
            "num_samples_requested": args.num_samples,
            "num_samples_attempted": len(records),
            "num_empty_decoded": num_empty,
            "tokenizer": tokenizer_name,
            "tokenizer_vocab_size": model_special_ids["vocab_size"],
            "tokenizer_bos_token_id": model_special_ids.get("bos_token_id"),
            "tokenizer_eos_token_id": model_special_ids.get("eos_token_id"),
            "tokenizer_pad_token_id": model_special_ids.get("pad_token_id"),
            "tokenizer_mask_token_id": model_special_ids.get("mask_token_id"),
            "mean_mask_id_fraction": (
                sum(r["diagnostics"]["mask_id_fraction_in_continuation"] for r in records)
                / len(records)
                if records
                else None
            ),
            "planner": args.planner,
            "num_flow_steps": effective_num_flow_steps,
            "time_schedule": args.time_schedule,
            "mix_alpha": args.mix_alpha,
            "t_grid": [float(x) for x in t_grid.tolist()],
            "u_grid_tau": [float(x) for x in u_grid.tolist()],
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
