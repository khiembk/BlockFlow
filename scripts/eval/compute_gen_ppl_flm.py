#!/usr/bin/env python
"""P10: `gen_ppl_flm_compatible` -- a second, separately-named GenPPL metric
matching the official FLM evaluator's exact protocol (arXiv:2602.16813,
`metrics.py::Metrics.record_generative_perplexity`, repo david3684/flm),
for apples-to-apples comparison with FLM/ELF/MDLM/Duo's own reported
numbers. Does NOT touch `compute_gen_ppl.py` or its `gen_ppl`/`mean_nll`
values -- this is a strictly additive metric.

Protocol (matches the official FLM/ELF implementations exactly, verified by
`tests/test_compute_gen_ppl_flm.py` importing FLM's own `Metrics` class on
a shared sample set):
  1. Decode the saved RAW full token-id canvas (not the already-stripped
     `"samples"` text) with the generation tokenizer (bert-base-uncased for
     LM1B runs, gpt2 -- registered via the same special-token utility
     training used -- for OWT runs), `skip_special_tokens=False` -- FLM's own
     `tokenizer.batch_decode(samples)` call has no `skip_special_tokens`
     argument, which defaults to False in HF, i.e. CLS/SEP are retained as
     literal text.
  2. Re-tokenize that text with the frozen scoring model's own tokenizer
     (gpt2-large), `truncation=True, padding=True, max_length=128` for
     LM1B (1024 for OWT) -- FLM's `_eval_retokenize`. The scoring
     tokenizer's pad token is set to its own eos token (GPT-2 has no pad
     token by default), matching FLM/ELF's `Metrics.__init__`.
  3. Shifted next-token cross-entropy, per-token, no reduction.
  4. Valid-token mask = (first occurrence of the eos/pad token) OR (token
     is not eos/pad) -- counts real content tokens plus exactly one
     terminal eos/pad token, ignoring every eos/pad token after that.
  5. Aggregate as a single CORPUS-level statistic, not a mean of per-sample
     perplexities: `gen_ppl_flm_compatible = exp(sum(nll * valid) /
     sum(valid))` over every sample and every batch (FLM's `NLL`/
     `Perplexity` torchmetrics accumulator).

One deliberate deviation from the literal FLM code (per the task's own
instruction, "process incomplete final batches without dropping samples"):
FLM's own batching integer-divides (`samples.shape[0] // batch_size`),
silently dropping a final partial batch -- confirmed by reading
`metrics.py` directly. ELF's independent implementation of the identical
formula instead ceiling-divides (`(n + batch_size - 1) // batch_size`),
processing every sample. This module follows ELF's (lossless) batching,
not FLM's (lossy) one -- the scored LOSS FORMULA is unchanged either way,
only whether every sample contributes.
"""
import argparse
import json
import math
from pathlib import Path

import hydra.utils
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.utils import maybe_add_missing_special_tokens, register_useful_resolvers

register_useful_resolvers()

LM1B_MAX_LENGTH = 128
OWT_MAX_LENGTH = 1024


def resolve_and_validate_source_tokenizer(tokenizer_name: str, config_path: str | None):
    """P13a: `raw_full_ids` can contain the training run's registered
    special ids (e.g. SetFlow-on-GPT-2's mask_token_id=50257), which a raw
    `AutoTokenizer.from_pretrained("gpt2")` silently DROPS when decoding
    (`tokenizer.decode([50257]) == ""`, no error) -- apply the SAME
    registration utility training used (`maybe_add_missing_special_tokens`)
    before decoding, exactly mirroring
    `generate_samples_setflow.resolve_and_validate_tokenizer`. When
    `config_path` is given, also assert the registered tokenizer agrees
    with the checkpoint's own ACTUAL resolved model config (vocab size +
    every special id) -- compares against the instantiated `SetFlowConfig`
    (cheap: no weights, no GPU), not the raw `tokenization_config` dict,
    since `SetFlowConfig` overrides bos/eos from cls/sep for BERT-family
    tokenizers (the model's real bos/eos are 101/102, not
    `tokenization_config`'s own pre-override 102/102). `config_path` is
    optional for standalone/manual invocations that don't have a config
    handy, but every periodic-eval call site should always pass it."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer = maybe_add_missing_special_tokens(tokenizer)
    if config_path is None:
        return tokenizer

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
            f"vocab_size: {len(tokenizer)} != {model_special_ids['vocab_size']}"
        )
    for key in ("bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id"):
        eval_value = getattr(tokenizer, key, None)
        saved_value = model_special_ids.get(key)
        if key in ("bos_token_id", "eos_token_id"):
            cls_id = getattr(tokenizer, "cls_token_id", None)
            sep_id = getattr(tokenizer, "sep_token_id", None)
            if cls_id is not None and sep_id is not None:
                eval_value = cls_id if key == "bos_token_id" else sep_id
        if eval_value != saved_value:
            mismatches.append(f"{key}: {eval_value!r} != {saved_value!r}")
    if mismatches:
        raise ValueError(
            f"Resolved source tokenizer {tokenizer_name!r} does not match "
            f"the checkpoint's own resolved model config at "
            f"{config_path!r}: " + "; ".join(mismatches)
        )
    return tokenizer


def decode_raw_ids_with_specials(
    raw_full_ids_list: list[list[int]], source_tokenizer
) -> list[str]:
    """Step 1: decode with specials retained (CLS/SEP kept as literal
    text), matching FLM's `tokenizer.batch_decode(samples)` (no
    `skip_special_tokens` kwarg -> HF default False)."""
    return [
        source_tokenizer.decode(ids, skip_special_tokens=False)
        for ids in raw_full_ids_list
    ]


def _get_eval_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def _retokenize_group(texts: list[str], tokenizer, max_length: int, device):
    """Step 2: FLM's `_eval_retokenize`'s non-llama branch exactly."""
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        return_token_type_ids=False,
        return_attention_mask=True,
        truncation=True,
        padding=True,
        max_length=max_length,
    )
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device)


def _score_batch(sample_chunk: torch.Tensor, eval_model, eos_token_id: int) -> tuple:
    """Steps 3-4: shifted CE + first-eos-or-non-eos valid-token mask.
    Returns (weighted_nll_sum, valid_token_count) as plain floats, exactly
    matching FLM's `nlls * valid_tokens` / `valid_tokens` accumulation."""
    with torch.no_grad():
        logits = eval_model(sample_chunk).logits
    logits = logits.transpose(-1, -2)
    nlls = F.cross_entropy(
        logits[..., :-1], sample_chunk[..., 1:], reduction="none"
    )
    is_eos = sample_chunk == eos_token_id
    first_eos = is_eos.cumsum(-1) == 1
    token_mask = sample_chunk != eos_token_id
    valid_tokens = (first_eos[..., 1:] | token_mask[..., 1:]).to(nlls.dtype)
    weighted_nll_sum = float((nlls * valid_tokens).sum().item())
    valid_token_count = float(valid_tokens.sum().item())
    return weighted_nll_sum, valid_token_count


def _score_batch_with_oom_backoff(sample_chunk: torch.Tensor, eval_model, eos_token_id: int) -> tuple:
    """This scorer frequently shares a GPU with the OWT training job (the
    periodic eval watcher runs concurrently with training, not on a
    dedicated device), so free memory at scoring time can be very tight and
    fluctuates with whatever the training step is currently doing -- a
    `scoring_batch_size` that fit a moment ago can OOM now. On
    `torch.OutOfMemoryError`, empty the cache and retry with the chunk split
    in half, down to a single sample; a single-sample OOM is a genuine
    "no memory at all" condition and is allowed to propagate rather than
    being silently swallowed."""
    try:
        return _score_batch(sample_chunk, eval_model, eos_token_id)
    except torch.cuda.OutOfMemoryError:
        if sample_chunk.shape[0] <= 1:
            raise
        torch.cuda.empty_cache()
        mid = sample_chunk.shape[0] // 2
        nll_a, count_a = _score_batch_with_oom_backoff(sample_chunk[:mid], eval_model, eos_token_id)
        torch.cuda.empty_cache()
        nll_b, count_b = _score_batch_with_oom_backoff(sample_chunk[mid:], eval_model, eos_token_id)
        return nll_a + nll_b, count_a + count_b


def compute_gen_ppl_flm_compatible(
    raw_full_ids_list: list[list[int]],
    source_tokenizer,
    eval_model_name: str = "gpt2-large",
    max_length: int = LM1B_MAX_LENGTH,
    reference_group_size: int = 32,
    scoring_batch_size: int = 8,
    device: str = "cuda:0",
) -> dict:
    """Full pipeline (Steps 1-5), batching `raw_full_ids_list` into
    `reference_group_size`-sized groups for the retokenize/pad step (so
    padding is bounded by each group's own max length, not the whole
    corpus's), then `scoring_batch_size`-sized sub-batches for the actual
    forward pass -- ceiling-divided within each group, so the very last,
    possibly-partial sub-batch of the very last, possibly-partial group is
    still scored (no samples dropped)."""
    eval_model = AutoModelForCausalLM.from_pretrained(eval_model_name).eval()
    eval_model = eval_model.to(device)
    tokenizer = _get_eval_tokenizer(eval_model_name)
    eos_token_id = tokenizer.eos_token_id

    texts = decode_raw_ids_with_specials(raw_full_ids_list, source_tokenizer)
    total_weighted_nll = 0.0
    total_valid_tokens = 0.0
    num_samples_scored = 0

    for group_start in range(0, len(texts), reference_group_size):
        group_texts = texts[group_start : group_start + reference_group_size]
        input_ids, _attn_mask = _retokenize_group(
            group_texts, tokenizer, max_length, device
        )
        num_in_group = input_ids.shape[0]
        num_sub_batches = math.ceil(num_in_group / scoring_batch_size)
        for b in range(num_sub_batches):
            lo = b * scoring_batch_size
            hi = min(lo + scoring_batch_size, num_in_group)
            sample_chunk = input_ids[lo:hi]
            if sample_chunk.shape[-1] < 2:
                continue
            weighted_nll, valid_count = _score_batch_with_oom_backoff(
                sample_chunk, eval_model, eos_token_id
            )
            total_weighted_nll += weighted_nll
            total_valid_tokens += valid_count
            num_samples_scored += sample_chunk.shape[0]

    if total_valid_tokens == 0:
        return {
            "gen_ppl_flm_compatible": None,
            "num_samples_scored": 0,
            "total_valid_tokens": 0,
            "eval_model_name": eval_model_name,
            "max_length": max_length,
        }

    mean_nll = total_weighted_nll / total_valid_tokens
    return {
        "gen_ppl_flm_compatible": float(torch.exp(torch.tensor(mean_nll)).item()),
        "mean_nll_flm_compatible": mean_nll,
        "num_samples_scored": num_samples_scored,
        "total_valid_tokens": int(total_valid_tokens),
        "eval_model_name": eval_model_name,
        "max_length": max_length,
        "reference_group_size": reference_group_size,
        "scoring_batch_size": scoring_batch_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--source-tokenizer", default="bert-base-uncased")
    parser.add_argument(
        "--config-path", default=None,
        help="Checkpoint's saved resolved Hydra config -- when given, the "
        "resolved source tokenizer (after the same special-token "
        "registration training used) is asserted to match the "
        "checkpoint's own tokenization_config (P13a). Optional for "
        "standalone/manual invocations without a config handy.",
    )
    parser.add_argument("--eval-model-name", default="gpt2-large")
    parser.add_argument("--max-length", type=int, default=LM1B_MAX_LENGTH)
    parser.add_argument("--reference-group-size", type=int, default=32)
    parser.add_argument("--scoring-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    data = json.loads(Path(args.samples_path).read_text())
    records = data["records"]
    raw_full_ids_list = [r["raw_full_ids"] for r in records]

    source_tokenizer = resolve_and_validate_source_tokenizer(
        args.source_tokenizer, args.config_path
    )
    device = args.device if torch.cuda.is_available() else "cpu"
    result = compute_gen_ppl_flm_compatible(
        raw_full_ids_list,
        source_tokenizer,
        eval_model_name=args.eval_model_name,
        max_length=args.max_length,
        reference_group_size=args.reference_group_size,
        scoring_batch_size=args.scoring_batch_size,
        device=device,
    )
    result["samples_path"] = str(args.samples_path)
    result["source_tokenizer"] = args.source_tokenizer
    result["source_tokenizer_vocab_size"] = len(source_tokenizer)
    result["source_tokenizer_mask_token_id"] = getattr(
        source_tokenizer, "mask_token_id", None
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
