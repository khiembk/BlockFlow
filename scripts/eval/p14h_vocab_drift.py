"""P14h Phase 1: Jensen-Shannon divergence (nats) between each policy's
corpus-level unigram distribution (non-special continuation token IDs, raw
BERT-uncased vocabulary, 30522-dim) and a SINGLE fixed real-LM1B reference
distribution (same 1000 rows as MAUVE subset 0) -- one vocabulary, one real
reference, shared across all six policies, per the task's instruction.
Also reports top-100 frequency mass (reusing the existing training-derived
top-100 list unchanged), the most over-represented token IDs relative to
the real reference, and unique-type count at equal total token counts
(subsampling the larger corpus down to the smaller corpus's token count
before comparing).
"""
import argparse
import json
import math
import random
from collections import Counter

from transformers import AutoTokenizer

from scripts.eval.p14h_real_reference import load_real_reference_raw_ids

CLS_ID, SEP_ID, UNK_ID, PAD_ID = 101, 102, 100, 0
SPECIAL_IDS = {CLS_ID, SEP_ID, UNK_ID, PAD_ID}
VOCAB_SIZE = 30522
TOP100_PATH = "outputs/p14d/calibration/top100_concentration_list.json"


def clean_tokens(raw_ids_list):
    out = []
    for ids in raw_ids_list:
        out.extend(t for t in ids[1:] if t not in SPECIAL_IDS)
    return out


def shannon_entropy_from_counts(counts: Counter, total: int) -> float:
    return -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)


def jensen_shannon_divergence_nats(counts_p: Counter, total_p: int, counts_q: Counter, total_q: int) -> float:
    """JS(P,Q) = H(M) - 0.5*H(P) - 0.5*H(Q), M = 0.5*(P+Q) -- avoids explicit
    zero-count handling since entropy sums only over nonzero support."""
    h_p = shannon_entropy_from_counts(counts_p, total_p)
    h_q = shannon_entropy_from_counts(counts_q, total_q)
    merged = Counter()
    for tok, c in counts_p.items():
        merged[tok] += 0.5 * (c / total_p)
    for tok, c in counts_q.items():
        merged[tok] += 0.5 * (c / total_q)
    h_m = -sum(p * math.log(p) for p in merged.values() if p > 0)
    return h_m - 0.5 * h_p - 0.5 * h_q


def top100_mass(counts: Counter, total: int, top100_ids: set) -> float:
    return sum(c for tok, c in counts.items() if tok in top100_ids) / total


def most_overrepresented(counts: Counter, total: int, ref_counts: Counter, ref_total: int, tokenizer, k=15):
    """Ranks only tokens that DO appear in the real reference (ref_freq>0)
    -- at N=1000 real samples (~127k tokens), most of the 30522-dim
    vocabulary has zero real-reference count, which would otherwise make
    "ratio=inf" an enormous, uninformative tied bucket dominated by
    arbitrary rare/one-off tokens rather than genuinely over-used common
    words."""
    ratios = []
    for tok, c in counts.items():
        ref_c = ref_counts.get(tok, 0)
        if ref_c == 0:
            continue
        freq = c / total
        ref_freq = ref_c / ref_total
        ratios.append((freq / ref_freq, tok, freq, ref_freq))
    ratios.sort(key=lambda x: -x[0])
    return [
        {"token_id": tok, "token_str": tokenizer.convert_ids_to_tokens([tok])[0], "freq": freq,
         "ref_freq": ref_freq, "ratio": ratio}
        for ratio, tok, freq, ref_freq in ratios[:k]
    ]


def unique_types_at_equal_count(tokens_a, tokens_b, seed=42):
    n = min(len(tokens_a), len(tokens_b))
    rng = random.Random(seed)
    sample_a = tokens_a if len(tokens_a) == n else rng.sample(tokens_a, n)
    sample_b = tokens_b if len(tokens_b) == n else rng.sample(tokens_b, n)
    return len(set(sample_a)), len(set(sample_b)), n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", required=True, help="name=path_to_merged_n1000.json pairs")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    top100 = json.loads(open(TOP100_PATH).read())
    top100_ids = set(top100["top_token_ids"])

    real_ids, _, _ = load_real_reference_raw_ids()
    real_tokens = clean_tokens(real_ids)
    real_counts = Counter(real_tokens)
    real_total = len(real_tokens)

    report = {
        "real_reference": {
            "total_tokens": real_total, "distinct_types": len(real_counts),
            "top100_mass": top100_mass(real_counts, real_total, top100_ids),
        },
    }
    for pair in args.arms:
        name, path = pair.split("=", 1)
        with open(path) as f:
            data = json.load(f)
        raw_ids_list = [r["raw_full_ids"] for r in data["records"]]
        tokens = clean_tokens(raw_ids_list)
        counts = Counter(tokens)
        total = len(tokens)
        js = jensen_shannon_divergence_nats(counts, total, real_counts, real_total)
        n_a, n_b, n_equal = unique_types_at_equal_count(tokens, real_tokens)
        report[name] = {
            "total_tokens": total, "distinct_types": total and len(counts),
            "js_divergence_nats_vs_real": js,
            "top100_mass": top100_mass(counts, total, top100_ids),
            "most_overrepresented_vs_real": most_overrepresented(counts, total, real_counts, real_total, tokenizer),
            "unique_types_at_equal_token_count": {"arm": n_a, "real_reference": n_b, "n_tokens_compared": n_equal},
        }
        print(f"{name}: JS={js:.4f} nats, top100_mass={report[name]['top100_mass']:.3f}")

    with open(args.output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
