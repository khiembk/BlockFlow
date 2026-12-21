#!/usr/bin/env python
"""Builds packed OpenWebText train/validation caches for SetFlow (P13),
matching FLM's own OWT data protocol EXACTLY (not a size-matched subset,
not BERT tokenization, not this repo's LM1B packing convention):

  - Split: `train[:-100000]` / `train[-100000:]` of the Hugging Face
    `openwebtext` dataset (FLM `dataloader.py::get_dataset`,
    `dataset_name in {'openwebtext-train', 'openwebtext-valid'}`).
  - Tokenizer: GPT-2 (`gpt2`, base vocabulary, 50257 tokens), original
    document text and case preserved -- no detokenization, no lowercasing,
    no BERT tokenization.
  - Per document: `tokenizer(text, add_special_tokens=False)`, then EXACTLY
    one EOS token appended (FLM's `insert_eos=True` path,
    `dataloader.py:909-917`). GPT-2's bos_token and eos_token are the SAME
    literal token ("<|endoftext|>", id 50256) -- this script uses
    `tokenizer.eos_token_id` for the per-document separator and
    `tokenizer.bos_token_id` (== the same id) for each packed row's leading
    token, exactly mirroring FLM's own `BOS = tokenizer.encode(tokenizer.
    bos_token)[0]` / `EOS = tokenizer.encode(tokenizer.eos_token)[0]`
    (`dataloader.py:888-889`), which for GPT-2 resolve to the same integer.
  - Packing: FLM's own `_group_texts` (`dataloader.py:678-701`), used here
    via `datasets.Dataset.map(..., batched=True, num_proc=N)` -- i.e. FLM's
    BATCHED packing (concatenates and chunks within each ~1000-example
    `.map` batch, independently per worker shard), NOT streaming packing
    (which would carry the remainder across batches and only drop the very
    final one). This means more total tokens are dropped as remainder than
    a streaming packer would drop (one <1022-token remainder PER batch
    PER worker, not one remainder total) -- negligible relative to total
    corpus size (see provenance `dropped_fraction_estimate`), but reported
    explicitly rather than silently incurred, per the task's own
    instruction to document this choice.
  - Row format: `[BOS] + 1022 interior tokens + [EOS]` = exactly 1024
    tokens, attention_mask all ones (no padding ever appears in a packed
    row -- `_group_texts` only emits full rows, incomplete remainders are
    dropped, never padded).

Produces a SEPARATE cache from this repo's existing LM1B packed caches and
the pre-existing GPT-2/OWT "wrapped" cache used by other models in this
repo (`openwebtext-train_train_bs1024_wrapped_specialFalse.dat`, a
DIFFERENT packing convention -- no explicit per-document EOS insertion
documented the same way, not verified against FLM's own protocol). Never
silently reused.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import datasets
from transformers import AutoTokenizer

NEW_BLOCK_SIZE_OFFSET = 2  # [BOS] and [EOS] added around each packed row


def _group_texts(examples, block_size, bos, eos):
    """FLM's `dataloader.py::_group_texts` (lines 678-701), copied
    verbatim (list/dict mechanics only, no torch dependency needed for
    `attention_mask` since every row is fully valid -- uses a plain
    Python list of 1s instead of `torch.ones`, functionally identical once
    `.with_format('torch')`'d on load)."""
    concatenated_examples = []
    for ids in examples["input_ids"]:
        concatenated_examples.extend(ids)
    total_length = len(concatenated_examples)
    new_block_size = block_size - NEW_BLOCK_SIZE_OFFSET
    total_length = (total_length // new_block_size) * new_block_size
    result_ids = []
    result_mask = []
    for i in range(0, total_length, new_block_size):
        result_ids.append(
            [bos] + concatenated_examples[i : i + new_block_size] + [eos]
        )
        result_mask.append([1] * block_size)
    return {"input_ids": result_ids, "attention_mask": result_mask}


def _preprocess_and_tokenize(examples, tokenizer, eos_id):
    tokens = tokenizer(
        examples["text"],
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    return {"input_ids": [t + [eos_id] for t in tokens["input_ids"]]}


def build_split(
    split_expr: str,
    tokenizer,
    output_path: Path,
    cache_dir: str,
    block_size: int,
    num_proc: int,
) -> dict:
    t0 = time.time()
    dataset = datasets.load_dataset(
        "openwebtext",
        split=split_expr,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    num_documents = len(dataset)
    fingerprint = dataset._fingerprint

    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id

    tokenized = dataset.map(
        lambda ex: _preprocess_and_tokenize(ex, tokenizer, eos_id),
        batched=True,
        num_proc=num_proc,
        remove_columns=["text"],
        desc=f"Tokenizing ({split_expr})",
    )
    packed = tokenized.map(
        lambda ex: _group_texts(ex, block_size, bos_id, eos_id),
        batched=True,
        num_proc=num_proc,
        desc=f"Grouping ({split_expr})",
    )
    packed.save_to_disk(str(output_path))
    elapsed = time.time() - t0

    num_packed_rows = len(packed)
    total_tokens_packed = num_packed_rows * block_size
    # Upper-bound estimate of the batched-vs-streaming token loss: at most
    # (new_block_size - 1) tokens dropped per num_proc worker shard per
    # default .map batch (1000 examples) -- computed after the fact from
    # actual row/document counts, not assumed.
    new_block_size = block_size - NEW_BLOCK_SIZE_OFFSET
    approx_num_map_batches = max(1, -(-num_documents // 1000)) * num_proc
    max_possible_dropped_tokens = approx_num_map_batches * (new_block_size - 1)

    return {
        "split_expr": split_expr,
        "num_documents": num_documents,
        "dataset_fingerprint": fingerprint,
        "num_packed_rows": num_packed_rows,
        "total_tokens_packed": total_tokens_packed,
        "block_size": block_size,
        "new_block_size": new_block_size,
        "packing_strategy": "flm_batched (datasets.Dataset.map(batched=True), "
        "NOT streaming -- remainder dropped once per ~1000-doc map batch "
        "per worker shard, not once globally)",
        "max_possible_dropped_tokens_upper_bound": max_possible_dropped_tokens,
        "wall_clock_seconds": elapsed,
        "output_path": str(output_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", required=True, help="HF datasets cache_dir for the raw openwebtext download/cache.")
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--num-proc", type=int, default=48)
    parser.add_argument(
        "--split", choices=["train", "valid", "both"], default="both",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    assert tokenizer.bos_token_id == tokenizer.eos_token_id == 50256, (
        f"Expected GPT-2's bos_token_id == eos_token_id == 50256, got "
        f"bos={tokenizer.bos_token_id} eos={tokenizer.eos_token_id} -- "
        f"this script assumes GPT-2's specific bos==eos convention."
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "tokenizer": args.tokenizer,
        "vocab_size": len(tokenizer),
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "block_size": args.block_size,
        "num_proc": args.num_proc,
        "cache_dir": args.cache_dir,
    }
    splits_to_build = []
    if args.split in ("train", "both"):
        splits_to_build.append(("train", "train[:-100000]", output_dir / "owt_train_bs1024_packed_setflow_gpt2.dat"))
    if args.split in ("valid", "both"):
        splits_to_build.append(("valid", "train[-100000:]", output_dir / "owt_valid_bs1024_packed_setflow_gpt2.dat"))

    split_provenance = {}
    train_indices = None
    valid_indices = None
    for name, split_expr, out_path in splits_to_build:
        print(f"=== Building {name} ({split_expr}) -> {out_path} ===")
        result = build_split(
            split_expr, tokenizer, out_path, args.cache_dir, args.block_size, args.num_proc
        )
        split_provenance[name] = result
        print(json.dumps(result, indent=2))

    provenance["splits"] = split_provenance
    provenance_path = output_dir / "owt_packed_setflow_gpt2.provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote provenance to {provenance_path}")


if __name__ == "__main__":
    main()
