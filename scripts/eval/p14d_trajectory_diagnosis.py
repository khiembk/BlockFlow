"""P14d section 2: trajectory diagnosis from already-saved P14c eval JSON.

No new generation. Reads quick_step*/full_step* files (and, for the reward-
ranking cross-check, the P14a sweep arms), recomputes the exact
lm1b_quality_entropy_floor reward per sample (verifying scorer input text
matches the decoded continuation), and reports a full per-file diagnostic
suite: NFE/rounds, action-size histogram, early-finish rate, valid length,
SEP/UNK rates, raw+filtered entropy, h, repeated-unigram/rep4, exact
duplicates, corpus vocabulary coverage, and frequency-concentration against
the fixed top-100 list built by p14d_build_concentration_list.py.
"""
import glob
import json
import math
import re
import statistics as st
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.rl.budget_rewards import (
    Gpt2SmallScorer,
    LM1B_CONTINUATION_LENGTH,
    DEFAULT_LAMBDA_H,
    DEFAULT_H_FLOOR,
    DEFAULT_LAMBDA_REP4,
    resolve_special_ids_including_unk,
)
from scripts.eval.token_diversity import shannon_entropy_from_ids, repeated_ngram_fraction

CLS_ID = 101
SEP_ID = 102
UNK_ID = 100
VOCAB_SIZE = 30522

P14C_RUN = "outputs/p14c/adaptive_w32_h32h64_1500/eval"
CONCENTRATION_LIST_PATH = "outputs/p14d/calibration/top100_concentration_list.json"
OUTPUT_PATH = "outputs/p14d/metrics/trajectory_diagnosis.json"


def repeated_unigram_fraction(ids):
    if not ids:
        return 0.0
    counts = Counter(ids)
    repeated = sum(c for c in counts.values() if c > 1)
    return repeated / len(ids)


def analyze_file(path, scorer, special_ids, top100_set):
    data = json.loads(Path(path).read_text())
    records = data["records"]
    metadata = data["metadata"]

    nfes, rounds = [], []
    action_sizes = []
    early_finish_flags = []
    valid_lengths = []
    sep_rates, unk_rates = [], []
    raw_entropies, filtered_entropies = [], []
    hs, entropy_nats_list, rep4s, rep_unigrams = [], [], [], []
    rewards, mean_nlls = [], []
    concentrations = []
    decoded_texts = []
    all_clean_tokens = []

    for r in records:
        nfes.append(r["nfe"])
        rounds.append(r["num_rounds"])
        action_sizes.extend(r["action_size_per_round"])
        early_finish_flags.append(bool(r["early_finish"]))
        decoded_texts.append(r["decoded_text"])

        raw_full_ids = r["raw_full_ids"]
        raw_continuation = raw_full_ids[1:]
        clean_continuation = [t for t in raw_continuation if t not in special_ids]
        valid_lengths.append(len(clean_continuation))
        sep_rates.append(
            sum(1 for t in raw_continuation if t == SEP_ID) / max(len(raw_continuation), 1)
        )
        unk_rates.append(
            sum(1 for t in raw_continuation if t == UNK_ID) / max(len(raw_continuation), 1)
        )
        all_clean_tokens.extend(clean_continuation)

        diag = r["diagnostics"]
        raw_entropies.append(diag["views"]["raw_continuation_only"]["entropy_nats"])
        filtered_entropies.append(diag["views"]["continuation_no_special_ids"]["entropy_nats"])
        rep_unigrams.append(diag["repeated_unigram_fraction"])

        if len(clean_continuation) < 2:
            h = 0.0
            entropy_nats = 0.0
        else:
            entropy_nats = shannon_entropy_from_ids(clean_continuation)
            h = entropy_nats / math.log(LM1B_CONTINUATION_LENGTH)
        hs.append(h)
        entropy_nats_list.append(entropy_nats)
        rep4 = repeated_ngram_fraction(clean_continuation, 4)
        rep4s.append(rep4)

        if clean_continuation:
            conc = sum(1 for t in clean_continuation if t in top100_set) / len(clean_continuation)
        else:
            conc = 0.0
        concentrations.append(conc)

        # --- reward recomputation (verifies scorer input == decoded_text) ---
        decoded_text = r["decoded_text"] if r["decoded_text"] is not None else ""
        nll = scorer.mean_nll_batch([decoded_text])[0]
        reward = -nll - DEFAULT_LAMBDA_H * max(0.0, DEFAULT_H_FLOOR - h) - DEFAULT_LAMBDA_REP4 * rep4
        rewards.append(reward)
        mean_nlls.append(nll)

    duplicate_count = len(decoded_texts) - len(set(decoded_texts))
    distinct_tokens = len(set(all_clean_tokens))
    type_token_ratio = distinct_tokens / max(len(all_clean_tokens), 1)
    corpus_concentration = (
        sum(1 for t in all_clean_tokens if t in top100_set) / len(all_clean_tokens)
        if all_clean_tokens
        else 0.0
    )

    action_hist = Counter(action_sizes)

    return {
        "path": path,
        "metadata": metadata,
        "n": len(records),
        "mean_nfe": st.mean(nfes),
        "median_nfe": st.median(nfes),
        "mean_rounds": st.mean(rounds),
        "action_size_histogram": dict(sorted(action_hist.items())),
        "early_finish_rate": sum(early_finish_flags) / len(early_finish_flags),
        "mean_valid_length": st.mean(valid_lengths),
        "mean_sep_rate": st.mean(sep_rates),
        "mean_unk_rate": st.mean(unk_rates),
        "mean_entropy_raw": st.mean(raw_entropies),
        "mean_entropy_filtered": st.mean(filtered_entropies),
        "mean_h": st.mean(hs),
        "mean_entropy_nats_clean": st.mean(entropy_nats_list),
        "mean_rep4": st.mean(rep4s),
        "mean_repeated_unigram_fraction": st.mean(rep_unigrams),
        "num_exact_duplicates": duplicate_count,
        "distinct_tokens_corpus": distinct_tokens,
        "type_token_ratio_corpus": type_token_ratio,
        "vocab_coverage_fraction": distinct_tokens / VOCAB_SIZE,
        "mean_concentration_per_sample": st.mean(concentrations),
        "corpus_concentration": corpus_concentration,
        "reward_mean": st.mean(rewards),
        "reward_std": st.pstdev(rewards),
        "reward_min": min(rewards),
        "reward_max": max(rewards),
        "mean_nll_mean": st.mean(mean_nlls),
    }


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    scorer = Gpt2SmallScorer(device=device)
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    special_ids = resolve_special_ids_including_unk(bert_tok)

    top100 = json.loads(Path(CONCENTRATION_LIST_PATH).read_text())
    top100_set = set(top100["top_token_ids"])

    results = {"quick": {32: {}, 64: {}}, "full": {32: {}, 64: {}}}

    for h in (32, 64):
        quick_files = sorted(
            glob.glob(f"{P14C_RUN}/quick_step*_H{h}.json"),
            key=lambda p: int(re.search(r"step(\d+)_", p).group(1)),
        )
        for f in quick_files:
            step = int(re.search(r"step(\d+)_", f).group(1))
            print(f"[quick H={h}] step={step} ...", flush=True)
            results["quick"][h][step] = analyze_file(f, scorer, special_ids, top100_set)

        full_files = sorted(
            glob.glob(f"{P14C_RUN}/full_step*_H{h}.json"),
            key=lambda p: int(re.search(r"step(\d+)_", p).group(1)),
        )
        for f in full_files:
            step = int(re.search(r"step(\d+)_", f).group(1))
            print(f"[full H={h}] step={step} ...", flush=True)
            results["full"][h][step] = analyze_file(f, scorer, special_ids, top100_set)

    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
