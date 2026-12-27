"""P14h Phase 1: cross-sample (corpus-level) repeated-4gram sharing --
distinct from within-sequence repetition (`repeated_4gram_fraction` in
`token_diversity.py`). Each 4-gram is counted once per sequence (deduped
within a sequence first, per the task's instruction); for every
(sequence, 4-gram) pair, checks whether that same 4-gram also appears in at
least one DIFFERENT sequence in the same corpus. Reports the share of such
pairs plus the 10 most-shared phrases (decoded back to text)."""
import argparse
import json
from collections import Counter

from transformers import AutoTokenizer

from scripts.eval.p14h_real_reference import load_real_reference_raw_ids

CLS_ID, SEP_ID, UNK_ID, PAD_ID = 101, 102, 100, 0
SPECIAL_IDS = {CLS_ID, SEP_ID, UNK_ID, PAD_ID}


def clean_continuation(ids):
    return [t for t in ids[1:] if t not in SPECIAL_IDS]


def ngrams(tokens, n=4):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}  # set -> dedup within sequence


def cross_sample_sharing(raw_ids_list, tokenizer, n=4, top_k=10):
    per_seq_ngrams = [ngrams(clean_continuation(ids), n) for ids in raw_ids_list]
    ngram_seq_count = Counter()
    total_pairs = 0
    for seq_ngrams in per_seq_ngrams:
        for g in seq_ngrams:
            ngram_seq_count[g] += 1
            total_pairs += 1
    shared_pairs = sum(count for g, count in ngram_seq_count.items() if count >= 2)
    share = shared_pairs / total_pairs if total_pairs else 0.0

    top_shared = sorted(
        ((g, c) for g, c in ngram_seq_count.items() if c >= 2), key=lambda kv: -kv[1]
    )[:top_k]
    top_shared_decoded = [
        {"phrase": tokenizer.decode(list(g), skip_special_tokens=True), "num_sequences": c}
        for g, c in top_shared
    ]
    return {
        "total_sequence_ngram_pairs": total_pairs,
        "shared_pairs": shared_pairs,
        "share_shared": share,
        "distinct_ngrams": len(ngram_seq_count),
        "top_shared_phrases": top_shared_decoded,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", required=True, help="name=path_to_merged_n1000.json pairs")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    report = {}
    for pair in args.arms:
        name, path = pair.split("=", 1)
        with open(path) as f:
            data = json.load(f)
        raw_ids_list = [r["raw_full_ids"] for r in data["records"]]
        report[name] = cross_sample_sharing(raw_ids_list, tokenizer)
        print(f"{name}: share_shared={report[name]['share_shared']:.4f} distinct_ngrams={report[name]['distinct_ngrams']}")

    real_ids, _, _ = load_real_reference_raw_ids()
    report["real_lm1b_reference"] = cross_sample_sharing(real_ids, tokenizer)

    with open(args.output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
