#!/usr/bin/env python
"""Builds the canonical packed LM1B cache for SetFlow (BlockFlow P9 Sec 3/3.1):
explicit CLS(101) sentence-stream start, SEP(102) inter-sentence delimiter,
128-token rows, no padding. The repo's existing "wrapped" caches
(lm1b_{train,test}_bs128_wrapped.dat) were audited and found to use CLS as
BOTH the start token and the inter-sentence delimiter (no SEP at all) --
confirmed via direct inspection, not inferred from filenames. This script
builds a new, independently named cache rather than overwriting those.
"""
import argparse
import glob
import hashlib
import json
import time
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer


class StreamPacker:
    """Deterministic streaming packer: Section 3.1's pseudocode, stateful so
    row-count/remainder/sentence-count can be reported after a single
    generator pass without accumulating the whole corpus in memory."""

    def __init__(self, bos_id: int, eos_id: int, length: int):
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.length = length
        self.stream: list[int] = []
        self.num_sentences = 0
        self.num_rows = 0

    def add_sentence(self, ids: list[int]) -> None:
        self.stream.extend(ids)
        self.stream.append(self.eos_id)
        self.num_sentences += 1

    def pop_ready_rows(self) -> list[dict]:
        rows = []
        interior_len = self.length - 2
        while len(self.stream) >= interior_len:
            interior = self.stream[:interior_len]
            del self.stream[:interior_len]
            rows.append(
                {
                    "input_ids": [self.bos_id] + interior + [self.eos_id],
                    "attention_mask": [1] * self.length,
                }
            )
            self.num_rows += 1
        return rows

    @property
    def remainder_size(self) -> int:
        return len(self.stream)


def row_generator(raw_arrow_paths, tokenizer, packer: StreamPacker, batch_size: int):
    for path in raw_arrow_paths:
        shard = Dataset.from_file(str(path))
        for start in range(0, len(shard), batch_size):
            texts = shard[start : start + batch_size]["text"]
            encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                packer.add_sentence(ids)
            for row in packer.pop_ready_rows():
                yield row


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
        # Allow plain explicit paths too (no glob expansion needed).
        raw_paths = [Path(p) for p in args.raw_arrow_glob]
    for p in raw_paths:
        assert p.exists(), f"raw arrow shard not found: {p}"

    packer = StreamPacker(bos_id=bos_id, eos_id=eos_id, length=args.length)
    t0 = time.time()
    ds_out = Dataset.from_generator(
        lambda: row_generator(raw_paths, tokenizer, packer, args.batch_size)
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
