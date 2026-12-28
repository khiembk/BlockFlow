"""P14i Phase A: aggregate corpus-level entropy/TTR/rep-4gram/SEP/NFE stats
for Arms A/B from their already-present per-record `diagnostics` field
(computed at generation time, same convention as P14h) -- no extra
generation or GPU pass needed."""
import argparse
import json

from transformers import AutoTokenizer


def aggregate(path):
    with open(path) as f:
        data = json.load(f)
    records = data["records"]
    bert = AutoTokenizer.from_pretrained("bert-base-uncased")
    sep_id = bert.sep_token_id
    special_ids = set(bert.all_special_ids)

    filtered_entropies = []
    raw_entropies = []
    rep4s = []
    all_clean_tokens = []
    sep_counts = []
    nfes = []
    ttr_ratios = []  # P14h's "TTR ratio" column = mean per-sample entropy-deficit
    # ratio (continuation_no_special_ids.ratio), NOT a genuine corpus-level
    # type-token ratio -- confirmed by reproducing native's reported 0.886
    # from this exact field. Matched here (same label) for comparability;
    # true corpus TTR (len(set(tokens))/len(tokens)) also reported separately.
    for r in records:
        diag = r["diagnostics"]
        filtered_entropies.append(diag["views"]["continuation_no_special_ids"]["entropy_nats"])
        raw_entropies.append(diag["views"]["raw_full_sequence"]["entropy_nats"])
        ttr_ratios.append(diag["views"]["continuation_no_special_ids"]["ratio"])
        rep4s.append(diag["repeated_4gram_fraction"])
        nfes.append(r["nfe"])
        continuation = r["raw_full_ids"][1:]
        clean = [t for t in continuation if t not in special_ids]
        all_clean_tokens.extend(clean)
        sep_counts.append(sum(1 for t in continuation if t == sep_id))

    n = len(records)
    return {
        "n_samples": n,
        "mean_filtered_entropy": sum(filtered_entropies) / n,
        "mean_raw_entropy": sum(raw_entropies) / n,
        "ttr_ratio": sum(ttr_ratios) / n,
        "mean_rep4": sum(rep4s) / n,
        "corpus_ttr_true": len(set(all_clean_tokens)) / len(all_clean_tokens),
        "total_clean_tokens": len(all_clean_tokens),
        "mean_sep_per_sample": sum(sep_counts) / n,
        "mean_nfe": sum(nfes) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="label=path pairs")
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()
    out = {}
    for item in args.inputs:
        label, path = item.split("=", 1)
        out[label] = aggregate(path)
        print(label, json.dumps(out[label], indent=2))
    with open(args.output_path, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
