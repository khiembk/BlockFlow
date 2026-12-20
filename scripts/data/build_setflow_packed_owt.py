#!/usr/bin/env python
"""Builds a packed OpenWebText cache for SetFlow using the exact same
CLS(101)-start/SEP(102)-delimiter/128-token-row convention as
`build_setflow_packed_lm1b.py` (BlockFlow P9 Sec 3/3.1), so a SetFlow run
trained on this cache is directly comparable (same tokenizer, same packing
rule, same model input format) to the existing LM1B-trained runs. OWT has
no official train/eval split -- `--max-docs` lets the eval cache be built
from a small slice of a held-out shard instead of the whole (much larger)
shard, keeping eval cost proportionate to the LM1B eval cache.
"""
import argparse
import glob
import hashlib
import json
import time
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

from scripts.data.build_setflow_packed_lm1b import StreamPacker


def row_generator(raw_arrow_paths, tokenizer, packer: StreamPacker, batch_size: int, max_docs):
    docs_seen = 0
    for path in raw_arrow_paths:
        shard = Dataset.from_file(str(path))
        if max_docs is not None:
            shard = shard.select(range(min(max_docs - docs_seen, len(shard))))
        for start in range(0, len(shard), batch_size):
            texts = shard[start : start + batch_size]["text"]
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                packer.add_sentence(ids)
            for row in packer.pop_ready_rows():
                yield row
            docs_seen += len(texts)
        if max_docs is not None and docs_seen >= max_docs:
            break


def fingerprint_inputs(raw_arrow_paths) -> dict:
    entries = []
    for path in raw_arrow_paths:
        st = Path(path).stat()
        entries.append({"path": str(path), "size_bytes": st.st_size, "mtime": st.st_mtime})
    digest = hashlib.sha256(
        json.dumps(entries, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {"files": entries, "sha256": digest}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-arrow-glob", required=True, nargs="+")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument(
        "--max-docs", type=int, default=None,
        help="Stop after this many source documents (for building a small held-out eval slice).",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    bos_id, eos_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    assert (bos_id, eos_id) == (101, 102), (
        f"Expected (CLS, SEP) == (101, 102) for bert-base-uncased, got "
        f"({bos_id}, {eos_id})"
    )

    raw_paths = sorted(
        Path(p) for g in args.raw_arrow_glob for p in glob.glob(g)
    )
    if not raw_paths:
        raw_paths = [Path(p) for p in args.raw_arrow_glob]
    for p in raw_paths:
        assert p.exists(), f"raw arrow shard not found: {p}"

    packer = StreamPacker(bos_id=bos_id, eos_id=eos_id, length=args.length)
    t0 = time.time()
    ds_out = Dataset.from_generator(
        lambda: row_generator(raw_paths, tokenizer, packer, args.batch_size, args.max_docs)
    )
    elapsed = time.time() - t0

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds_out.save_to_disk(str(output_path))

    provenance = {
        "raw_arrow_shards": fingerprint_inputs(raw_paths),
        "tokenizer": args.tokenizer,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "length": args.length,
        "max_docs": args.max_docs,
        "num_sentences": packer.num_sentences,
        "num_rows": packer.num_rows,
        "remainder_dropped_ids": packer.remainder_size,
        "wall_clock_seconds": elapsed,
        "output_path": str(output_path),
    }
    (output_path.parent / f"{output_path.name}.provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
