"""P14h Phase 1: sentence-boundary and length statistics, computed directly
from `raw_full_ids` (never inferred from decoded text, per the task's
instruction). Covers all six policies plus the real packed-LM1B reference
(same 1000 rows as MAUVE subset 0, via `p14h_real_reference.py`).
"""
import argparse
import json

from transformers import AutoTokenizer

from scripts.eval.p14h_real_reference import load_real_reference_raw_ids

CLS_ID, SEP_ID, UNK_ID, PAD_ID = 101, 102, 100, 0


def sep_and_length_stats(raw_ids_list, decoded_texts, gpt2_tokenizer):
    n = len(raw_ids_list)
    sep_counts = []
    zero_sep = 0
    gaps = []
    unk_rates = []
    pad_rates = []
    truncated = 0  # hit length 128 with no SEP in the final few positions (never properly closed)
    char_lens = []
    gpt2_lens = []

    for ids, text in zip(raw_ids_list, decoded_texts):
        continuation = ids[1:]  # drop seed/CLS at position 0
        sep_positions = [i for i, t in enumerate(continuation) if t == SEP_ID]
        sep_counts.append(len(sep_positions))
        if not sep_positions:
            zero_sep += 1
            truncated += 1  # never closed a single sentence in the full 127-token continuation
        else:
            prev = -1
            for p in sep_positions:
                gaps.append(p - prev - 1)
                prev = p
            if sep_positions[-1] != len(continuation) - 1:
                gaps.append(len(continuation) - 1 - sep_positions[-1])  # trailing partial segment
        unk_rates.append(sum(1 for t in continuation if t == UNK_ID) / max(len(continuation), 1))
        pad_rates.append(sum(1 for t in continuation if t == PAD_ID) / max(len(continuation), 1))
        char_lens.append(len(text))
        gpt2_lens.append(len(gpt2_tokenizer(text)["input_ids"]))

    sep_hist = {}
    for c in sep_counts:
        sep_hist[str(c)] = sep_hist.get(str(c), 0) + 1

    return {
        "n": n,
        "sep_count_histogram": dict(sorted(sep_hist.items(), key=lambda kv: int(kv[0]))),
        "mean_sep_count": sum(sep_counts) / n,
        "fraction_zero_sep": zero_sep / n,
        "mean_tokens_between_separators": sum(gaps) / len(gaps) if gaps else None,
        "mean_unk_rate": sum(unk_rates) / n,
        "mean_pad_rate": sum(pad_rates) / n,
        "truncation_rate": truncated / n,
        "mean_decoded_chars": sum(char_lens) / n,
        "mean_gpt2_large_tokens": sum(gpt2_lens) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", required=True, help="name=path_to_merged_n1000.json pairs")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2-large")

    report = {}
    for pair in args.arms:
        name, path = pair.split("=", 1)
        with open(path) as f:
            data = json.load(f)
        raw_ids_list = [r["raw_full_ids"] for r in data["records"]]
        texts = data["samples"]
        report[name] = sep_and_length_stats(raw_ids_list, texts, gpt2_tokenizer)
        print(f"{name}: {json.dumps(report[name], indent=None)[:200]}...")

    real_ids, real_texts, _ = load_real_reference_raw_ids()
    report["real_lm1b_reference"] = sep_and_length_stats(real_ids, real_texts, gpt2_tokenizer)

    with open(args.output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
