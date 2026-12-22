"""P14a: aggregate per-arm metrics (entropy/repetition/length diagnostics,
latency, NFE) from the already-generated sweep JSONs. GenPPL (clean + FLM)
and MAUVE are computed separately via the existing `compute_gen_ppl.py` /
`compute_gen_ppl_flm.py` / `robust_mauve_bootstrap.py` scripts (this script
only aggregates what is already embedded in each sample record, plus
latency, so it never re-runs the generator or re-scores anything)."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def aggregate_arm(records: list) -> dict:
    n = len(records)
    nfes = [r["nfe"] for r in records]
    rounds = [r["num_rounds"] for r in records]
    elapsed = [r["elapsed_sec"] for r in records if r.get("elapsed_sec") is not None]
    decoded_texts = [r["decoded_text"] for r in records]
    unique_texts = len(set(decoded_texts))
    text_counts = Counter(decoded_texts)
    most_common_text, most_common_count = text_counts.most_common(1)[0] if text_counts else ("", 0)

    entropies_raw = [r["diagnostics"]["views"]["raw_continuation_only"]["entropy_nats"] for r in records]
    entropies_filtered = [r["diagnostics"]["views"]["continuation_no_special_ids"]["entropy_nats"] for r in records]
    rep4s = [r["diagnostics"]["repeated_4gram_fraction"] for r in records]
    special_fracs = [r["diagnostics"]["special_id_fraction_in_continuation"] for r in records]
    valid_lengths = [r["diagnostics"]["views"]["continuation_no_special_ids"]["length"] for r in records]
    empty_count = sum(1 for t in decoded_texts if not t.strip())

    forced_stats_list = [r.get("forced_final_stats") for r in records if r.get("forced_final_stats")]

    result = {
        "n": n,
        "mean_nfe": statistics.mean(nfes),
        "mean_rounds": statistics.mean(rounds),
        "mean_entropy_raw_nats": statistics.mean(entropies_raw),
        "mean_entropy_filtered_nats": statistics.mean(entropies_filtered),
        "mean_seq_rep_4": statistics.mean(rep4s),
        "mean_special_fraction": statistics.mean(special_fracs),
        "mean_valid_length": statistics.mean(valid_lengths),
        "num_empty_decoded": empty_count,
        "unique_decoded_fraction": unique_texts / max(n, 1),
        "most_frequent_output_share": most_common_count / max(n, 1),
    }

    if elapsed:
        sorted_elapsed = sorted(elapsed)
        p95_idx = min(int(0.95 * len(sorted_elapsed)), len(sorted_elapsed) - 1)
        result["median_sec_per_sample"] = statistics.median(sorted_elapsed)
        result["p95_sec_per_sample"] = sorted_elapsed[p95_idx]
        result["throughput_samples_per_sec"] = 1.0 / statistics.mean(elapsed) if statistics.mean(elapsed) > 0 else None

    if forced_stats_list:
        result["mean_num_natural_singleton_forced"] = statistics.mean(
            s["num_natural_singleton_forced"] for s in forced_stats_list
        )
        result["mean_num_multi_token_forced_final"] = statistics.mean(
            s["num_multi_token_forced_final"] for s in forced_stats_list
        )
        result["mean_final_round_size"] = statistics.mean(s["final_round_size"] for s in forced_stats_list)

    if records and "total_rejections" in records[0]:
        result["mean_rejections_per_episode"] = statistics.mean(r["total_rejections"] for r in records)
        result["mean_fallback_rate"] = statistics.mean(r["fallback_rate"] for r in records)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    sweep_dir = Path(args.sweep_dir)
    arm_files = sorted(sweep_dir.glob("*.json"))
    results = {}
    for f in arm_files:
        data = json.loads(f.read_text())
        results[f.stem] = aggregate_arm(data["records"])

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
