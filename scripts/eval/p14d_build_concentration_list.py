"""P14d: build a fixed top-100 non-special WordPiece frequency list from a
disjoint LM1B TRAIN calibration shard (never the test shard used for eval /
MAUVE), for measuring "frequency concentration" in generated continuations.
Saves the list with full provenance (source file, SHA-256, sentences/tokens
counted) so the list itself is reproducible and auditable.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
from transformers import AutoTokenizer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shard", required=True)
    ap.add_argument("--num-sentences", type=int, default=50000)
    ap.add_argument("--tokenizer", default="bert-base-uncased")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--output-path", required=True)
    args = ap.parse_args()

    shard_path = Path(args.train_shard)
    file_sha256 = sha256_file(shard_path)

    with pa.memory_map(str(shard_path), "r") as source:
        reader = pa.ipc.open_stream(source)
        table = reader.read_all()
    col_names = table.column_names
    text_col = "text" if "text" in col_names else col_names[0]
    texts = table.column(text_col).to_pylist()[: args.num_sentences]

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    special_ids = set(tokenizer.all_special_ids)

    from collections import Counter

    counts = Counter()
    total_tokens = 0
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        for tok_id in ids:
            if tok_id in special_ids:
                continue
            counts[tok_id] += 1
            total_tokens += 1

    top = counts.most_common(args.top_k)
    top_ids = [tok_id for tok_id, _ in top]

    payload = {
        "description": (
            "Top-{} non-special WordPiece token ids by raw frequency, "
            "computed on a calibration subset of the LM1B TRAIN split "
            "(disjoint from the LM1B TEST split used for eval sample "
            "generation, MAUVE reference, and GenPPL). Used to measure "
            "'frequency concentration' (fraction of generated continuation "
            "tokens drawn from this fixed list) -- NOT a grammatical "
            "function-word label, purely a frequency-rank list."
        ).format(args.top_k),
        "provenance": {
            "source_file": str(shard_path),
            "source_file_sha256": file_sha256,
            "num_sentences_used": len(texts),
            "total_tokens_counted": total_tokens,
            "tokenizer": args.tokenizer,
        },
        "top_k": args.top_k,
        "top_token_ids": top_ids,
        "top_tokens_with_counts": [
            {
                "token_id": tok_id,
                "token_str": tokenizer.convert_ids_to_tokens([tok_id])[0],
                "count": cnt,
                "frequency": cnt / total_tokens,
            }
            for tok_id, cnt in top
        ],
    }

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {out_path} ({len(top_ids)} ids, {total_tokens} tokens counted from {len(texts)} sentences)")
    print("Top 20:", [t["token_str"] for t in payload["top_tokens_with_counts"][:20]])


if __name__ == "__main__":
    main()
