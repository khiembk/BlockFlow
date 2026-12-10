#!/usr/bin/env python
"""Pre-builds a MAUVE reference-subsets JSON for LM1B, decoded with the SAME
tokenizer the dataset was actually tokenized with (bert-base-uncased).

`scripts/eval/robust_mauve_bootstrap.py`'s own auto-build path
(`build_or_load_reference_subsets`) decodes reference rows with whatever
`--tokenizer` is passed, defaulting to "gpt2" -- for LM1B (tokenized with
bert-base-uncased in this repo's training configs), that would silently
decode BERT token ids through the GPT-2 vocabulary and produce garbage
reference text with no visible error. This script sidesteps that entirely by
writing the exact JSON schema `robust_mauve_bootstrap.py` expects directly
(it early-returns and skips its own auto-build if the target file already
exists), decoded with the correct tokenizer.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from src.datasets.preprocessed_dataset import load_preprocessed_dataset


def decode_rows(
    dataset, tokenizer, indices: list[int], skip_special_tokens: bool
) -> list[str]:
    texts = []
    for idx in indices:
        row = dataset[int(idx)]
        ids = row["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        text = tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
        if text.strip():
            texts.append(text)
    return texts


def build_reference_payload(
    dataset,
    tokenizer,
    dataset_path: str,
    reference_size: int,
    num_subsets: int,
    reference_seed: int,
    mauve_seed: int,
    skip_special_tokens: bool,
) -> dict:
    """Core logic, factored out of `main()` so it's unit-testable against a
    small synthetic dataset (see tests/test_build_lm1b_mauve_reference.py)
    without needing the real multi-GB LM1B dataset on disk."""
    dataset_size = len(dataset)
    if reference_size > dataset_size:
        raise ValueError(
            f"reference_size={reference_size} exceeds dataset size {dataset_size}"
        )

    rng = np.random.default_rng(reference_seed)
    subsets = []
    for subset_id in range(num_subsets):
        indices = rng.choice(dataset_size, size=reference_size, replace=False)
        indices = [int(x) for x in indices.tolist()]
        texts = decode_rows(dataset, tokenizer, indices, skip_special_tokens)
        if len(texts) != reference_size:
            raise ValueError(
                f"subset {subset_id} decoded to {len(texts)} non-empty texts, "
                f"expected {reference_size} (some rows decoded to "
                "whitespace-only text after stripping special tokens)"
            )
        subsets.append(
            {
                "subset_id": subset_id,
                "mauve_seed": int(mauve_seed + subset_id),
                "indices": indices,
                "texts": texts,
            }
        )

    return {
        "dataset_path": dataset_path,
        "dataset_size": int(dataset_size),
        "tokenizer": tokenizer.name_or_path,
        "skip_special_tokens": bool(skip_special_tokens),
        "reference_seed": int(reference_seed),
        "mauve_seed": int(mauve_seed),
        "reference_size": int(reference_size),
        "num_subsets": int(num_subsets),
        "subsets": subsets,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--reference-size", type=int, default=1000)
    parser.add_argument("--num-subsets", type=int, default=5)
    parser.add_argument("--reference-seed", type=int, default=20260701)
    parser.add_argument("--mauve-seed", type=int, default=1234)
    parser.add_argument(
        "--skip-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Strip special tokens ([CLS]/[SEP]/[PAD]) from decoded text. Must "
            "match whatever the generated-sample side uses for a fair"
            " comparison -- this repo's generation script defaults to the"
            " same True."
        ),
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    dataset = load_preprocessed_dataset(args.dataset_path)
    # Independently resampled per subset (with replacement across subsets, not
    # within one subset) -- matches robust_mauve_bootstrap.py's own semantics
    # (each subset is an independent draw from the full dataset, used to
    # bootstrap a mean/std over the MAUVE score rather than a single point
    # estimate).
    payload = build_reference_payload(
        dataset=dataset,
        tokenizer=tokenizer,
        dataset_path=args.dataset_path,
        reference_size=args.reference_size,
        num_subsets=args.num_subsets,
        reference_seed=args.reference_seed,
        mauve_seed=args.mauve_seed,
        skip_special_tokens=args.skip_special_tokens,
    )
    subsets = payload["subsets"]
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {len(subsets)} subsets of {args.reference_size} to {output_path}")


if __name__ == "__main__":
    main()
