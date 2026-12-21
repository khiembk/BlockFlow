#!/usr/bin/env python
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import mauve
import numpy as np
from transformers import AutoTokenizer

from scripts.eval.token_diversity import entropy_deficit, repeated_ngram_fraction
from scripts.utils import maybe_add_missing_special_tokens
from src.datasets.preprocessed_dataset import load_preprocessed_dataset


def fingerprint_dataset_path(dataset_path: str) -> str:
    """P13a: a dataset "identity" check needs more than the raw path string
    (a stale/rebuilt cache at the SAME path would pass a path-only check) --
    hash every file's path/size/mtime under `dataset_path` (works whether
    it's a single file or a `save_to_disk` directory), mirroring the
    provenance fingerprinting convention already used by
    `scripts/data/build_setflow_packed_owt_gpt2.py`."""
    root = Path(dataset_path)
    if root.is_file():
        files = [root]
    else:
        files = sorted(p for p in root.rglob("*") if p.is_file())
    entries = []
    for p in files:
        st = p.stat()
        entries.append({"path": str(p), "size_bytes": st.st_size, "mtime": st.st_mtime})
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True).encode("utf-8")
    ).hexdigest()


def infer_split_label(dataset_path: str) -> str:
    """Best-effort human-readable split label from the dataset filename
    (e.g. `owt_valid_bs1024_packed_setflow_gpt2.dat` -> "validation") --
    purely diagnostic/identity metadata, not used to change any behavior."""
    name = Path(dataset_path).name.lower()
    if "valid" in name:
        return "validation"
    if "test" in name:
        return "test"
    if "train" in name:
        return "train"
    return "unknown"


def load_samples(path: str) -> list[str]:
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        if "samples" in data:
            data = data["samples"]
        elif "generated_samples" in data:
            data = data["generated_samples"]
        else:
            data = list(data.values())

    samples = []
    for item in data:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = (
                item.get("text")
                or item.get("sample")
                or item.get("generated_text")
                or item.get("output")
            )
        else:
            text = str(item)
        if text and text.strip():
            samples.append(text)
    return samples


def decode_reference_rows(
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


def build_or_load_reference_subsets(args, tokenizer, sequence_length: int):
    """P13a: validates the FULL reference-cache identity against the
    current invocation before reuse -- dataset path, dataset fingerprint
    (path+size+mtime hash, catches a stale/rebuilt cache at the same
    path), split label, sequence length, tokenizer, special-token decoding
    policy, reference seed, MAUVE seed, reference size, and subset count.
    The earlier version of this check only compared reference_size/
    num_subsets/tokenizer/skip_special_tokens -- in particular it never
    checked `dataset_path` at all, so a reference built from one dataset
    (e.g. LM1B) could be silently reused against an invocation requesting
    a DIFFERENT dataset (e.g. OWT) as long as reference_size/num_subsets
    happened to coincidentally match. That gap is closed here.

    Grandfathering (treating a missing cached field as "not recorded, not
    mismatched") is preserved ONLY for the original four fields
    (reference_size/num_subsets/tokenizer/skip_special_tokens), so
    pre-existing LM1B reference files built before this fix keep working
    unchanged. The NEW identity fields this function adds (dataset_path,
    dataset_fingerprint, split_label, sequence_length, reference_seed,
    mauve_seed) are NEVER grandfathered for a dataset whose path indicates
    OWT -- an OWT reference file missing this metadata is always rejected,
    per the task's explicit "do not grandfather ... for new OWT runs"."""
    reference_path = Path(args.reference_subsets_json)
    is_owt = "owt" in Path(args.dataset_path).name.lower()
    current_fingerprint = fingerprint_dataset_path(args.dataset_path)
    current_split_label = infer_split_label(args.dataset_path)

    if reference_path.exists():
        payload = json.loads(reference_path.read_text())
        cached_size = payload.get("reference_size")
        cached_subsets = payload.get("num_subsets")
        cached_tokenizer = payload.get("tokenizer")
        cached_skip_special = payload.get("skip_special_tokens")
        mismatches = []
        if cached_size != args.reference_size or cached_subsets != args.num_subsets:
            mismatches.append(
                f"reference_size={cached_size} (requested {args.reference_size}), "
                f"num_subsets={cached_subsets} (requested {args.num_subsets})"
            )
        if cached_tokenizer is not None and cached_tokenizer != tokenizer.name_or_path:
            mismatches.append(
                f"tokenizer={cached_tokenizer!r} (requested {tokenizer.name_or_path!r})"
            )
        if cached_skip_special is not None and cached_skip_special != args.skip_special_tokens:
            mismatches.append(
                f"skip_special_tokens={cached_skip_special} "
                f"(requested {args.skip_special_tokens})"
            )

        # New identity fields: never grandfathered for OWT. For non-OWT
        # (legacy LM1B) reference files predating this fix, a missing
        # field is grandfathered (None means "not recorded"); once a
        # field IS recorded, it is always compared strictly regardless of
        # dataset family.
        new_fields = {
            "dataset_path": (args.dataset_path, payload.get("dataset_path")),
            "dataset_fingerprint": (current_fingerprint, payload.get("dataset_fingerprint")),
            "split_label": (current_split_label, payload.get("split_label")),
            "sequence_length": (sequence_length, payload.get("sequence_length")),
            "reference_seed": (args.reference_seed, payload.get("reference_seed")),
            "mauve_seed": (args.mauve_seed, payload.get("mauve_seed")),
        }
        for field_name, (requested, cached) in new_fields.items():
            if cached is None and not is_owt:
                continue  # grandfathered legacy (non-OWT) reference file
            if cached != requested:
                mismatches.append(
                    f"{field_name}={cached!r} (requested {requested!r})"
                )

        if mismatches:
            raise ValueError(
                f"{reference_path} does not match this invocation: "
                + "; ".join(mismatches)
                + ". Silently reusing a mismatched reference file produces either "
                "a silently-truncated comparison (main.py's `n = min(len(refs), "
                "len(samples))`), decoded text in the WRONG vocabulary/"
                "special-token convention that looks plausible but tanks MAUVE for "
                "reasons having nothing to do with sample quality, OR (the gap this "
                "check specifically closes) silently comparing against the WRONG "
                "DATASET entirely (e.g. an LM1B reference reused for an OWT run). "
                "Pass a --reference-subsets-json path that doesn't exist yet (to "
                "build a fresh reference matching this invocation) or that already "
                "matches."
            )
        return payload

    dataset = load_preprocessed_dataset(args.dataset_path)
    dataset_size = len(dataset)
    if args.reference_size > dataset_size:
        raise ValueError(
            f"reference_size={args.reference_size} exceeds dataset size {dataset_size}"
        )

    rng = np.random.default_rng(args.reference_seed)
    subsets = []
    for subset_id in range(args.num_subsets):
        indices = rng.choice(dataset_size, size=args.reference_size, replace=False)
        indices = [int(x) for x in indices.tolist()]
        texts = decode_reference_rows(dataset, tokenizer, indices, args.skip_special_tokens)
        if len(texts) != args.reference_size:
            raise ValueError(
                f"subset {subset_id} decoded to {len(texts)} non-empty texts, "
                f"expected {args.reference_size}"
            )
        subsets.append(
            {
                "subset_id": subset_id,
                "mauve_seed": int(args.mauve_seed + subset_id),
                "indices": indices,
                "texts": texts,
            }
        )

    payload = {
        "dataset_path": args.dataset_path,
        "dataset_fingerprint": current_fingerprint,
        "dataset_size": int(dataset_size),
        "split_label": current_split_label,
        "sequence_length": sequence_length,
        "tokenizer": tokenizer.name_or_path,
        "skip_special_tokens": bool(args.skip_special_tokens),
        "reference_seed": int(args.reference_seed),
        "mauve_seed": int(args.mauve_seed),
        "reference_size": int(args.reference_size),
        "num_subsets": int(args.num_subsets),
        "subsets": subsets,
    }
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def text_diagnostics(texts: list[str], tokenizer) -> dict:
    """P13a: "additionally record real OWT entropy under the same
    convention" -- re-tokenizes decoded text (source tokenizer,
    `add_special_tokens=False`, matching how generated samples are
    diagnosed in `generate_samples_setflow.token_diversity_diagnostics`)
    and reports mean per-sequence entropy/ratio plus repeat-4, so the
    reference's own text diversity is directly comparable to whatever is
    reported for generated samples, not just assumed to be "obviously
    diverse" because it's real text."""
    if not texts:
        return {"entropy_nats": None, "ratio": None, "repeated_4gram_fraction": None, "n": 0}
    entropies, ratios, reps = [], [], []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        stats = entropy_deficit(ids)
        entropies.append(stats["entropy_nats"])
        ratios.append(stats["ratio"])
        reps.append(repeated_ngram_fraction(ids, 4))
    n = len(entropies)
    return {
        "entropy_nats": sum(entropies) / n if n else None,
        "ratio": sum(ratios) / n if n else None,
        "repeated_4gram_fraction": sum(reps) / n if n else None,
        "n": n,
    }


def mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "sample_std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "count": int(len(arr)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="label=path")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--reference-subsets-json", required=True)
    parser.add_argument("--reference-size", type=int, default=1000)
    parser.add_argument("--num-subsets", type=int, default=5)
    parser.add_argument("--reference-seed", type=int, default=20260701)
    parser.add_argument("--mauve-seed", type=int, default=1234)
    parser.add_argument(
        "--tokenizer", default="bert-base-uncased",
        help="Must be the tokenizer the DATASET was actually tokenized with "
        "(bert-base-uncased for every LM1B cache in this repo), not the "
        "tokenizer MAUVE's own featurizer uses internally (GPT-2, unrelated) "
        "-- decoding BERT token ids through the wrong vocabulary produces "
        "plausible-looking garbage text with no error, see the bug this "
        "default previously caused (was 'gpt2').",
    )
    parser.add_argument(
        "--skip-special-tokens", action=argparse.BooleanOptionalAction, default=True,
        help="Strip [CLS]/[SEP]/[PAD] from decoded reference text. Must match "
        "whatever convention the GENERATED-sample side uses (this repo's "
        "generation scripts always decode with skip_special_tokens=True) -- "
        "a mismatch here means every reference text contains literal "
        "'[CLS]'/'[SEP]' substrings the generated text never does, which "
        "tanks MAUVE for a reason having nothing to do with sample quality.",
    )
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--max-generated", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # P13a: apply the same special-token registration training/generation
    # use (maybe_add_missing_special_tokens) -- consistency with the
    # generated-sample-side tokenizer, even though genuine corpus text
    # practically never contains a model-only id like mask_token_id.
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    tokenizer = maybe_add_missing_special_tokens(tokenizer)

    _probe_dataset = load_preprocessed_dataset(args.dataset_path)
    sequence_length = len(_probe_dataset[0]["input_ids"])
    del _probe_dataset

    reference_payload = build_or_load_reference_subsets(args, tokenizer, sequence_length)
    subsets = reference_payload["subsets"]
    is_preliminary = reference_payload["reference_size"] < 1000
    real_text_diagnostics = text_diagnostics(subsets[0]["texts"], tokenizer)

    all_results = {}
    for spec in args.input:
        label, sample_path = spec.split("=", 1)
        samples = load_samples(sample_path)
        if args.max_generated is not None:
            samples = samples[: args.max_generated]
        if not samples:
            raise ValueError(f"No generated samples found for {label}: {sample_path}")

        per_subset = []
        for subset in subsets:
            refs = subset["texts"]
            n = min(len(refs), len(samples))
            out = mauve.compute_mauve(
                p_text=refs[:n],
                q_text=samples[:n],
                device_id=args.device_id,
                seed=int(subset["mauve_seed"]),
                verbose=args.verbose,
            )
            row = {
                "subset_id": int(subset["subset_id"]),
                "mauve_seed": int(subset["mauve_seed"]),
                "num_reference": int(n),
                "num_generated": int(n),
                "mauve": float(out.mauve),
            }
            per_subset.append(row)
            (output_dir / f"{label}_partial.json").write_text(
                json.dumps(per_subset, indent=2) + "\n"
            )

        scores = [row["mauve"] for row in per_subset]
        generated_text_diagnostics = text_diagnostics(samples, tokenizer)
        summary = {
            "label": label,
            "input_path": sample_path,
            "reference_subsets_json": args.reference_subsets_json,
            "dataset_path": reference_payload["dataset_path"],
            "dataset_fingerprint": reference_payload.get("dataset_fingerprint"),
            "split_label": reference_payload.get("split_label"),
            "sequence_length": reference_payload.get("sequence_length"),
            "tokenizer": reference_payload["tokenizer"],
            "skip_special_tokens": reference_payload["skip_special_tokens"],
            "reference_seed": reference_payload["reference_seed"],
            "mauve_seed_base": reference_payload["mauve_seed"],
            "reference_size": reference_payload["reference_size"],
            "num_subsets": reference_payload["num_subsets"],
            "num_generated_available": len(samples),
            "is_preliminary": is_preliminary,
            "preliminary_warning": (
                "N < 1000 -- treat as a SCREENING estimate only, per the "
                "task's own instruction; use N=1000 for final comparisons."
                if is_preliminary
                else None
            ),
            "mauve_scores": per_subset,
            "mauve": mean_std(scores),
            "real_text_diagnostics": real_text_diagnostics,
            "generated_text_diagnostics": generated_text_diagnostics,
        }
        all_results[label] = summary
        (output_dir / f"{label}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )

    (output_dir / "summary.json").write_text(json.dumps(all_results, indent=2) + "\n")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
