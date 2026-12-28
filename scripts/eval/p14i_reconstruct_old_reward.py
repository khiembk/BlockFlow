"""P14i Phase A: reconstructs the actual P14g training reward
(`compute_lm1b_quality_entropy_floor_reward`, UNCHANGED, imported directly)
for every record in each of the 7 (or 9, including Arms A/B once generated)
saved corpora, using only `raw_full_ids`+`decoded_text` -- both present in
every saved record (confirmed in the manifest). Marks a record
`"unavailable"` only if either field is literally missing."""
import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional

from transformers import AutoTokenizer

from src.rl.budget_rewards import (
    DEFAULT_H_FLOOR,
    DEFAULT_LAMBDA_H,
    DEFAULT_LAMBDA_REP4,
    Gpt2SmallScorer,
    compute_lm1b_quality_entropy_floor_reward,
    resolve_special_ids_including_unk,
)

MANIFEST_PATH = "outputs/p14i/phase_a/manifest.json"
OUT_DIR = "outputs/p14i/phase_a/per_corpus"


@dataclass
class _StandInEpisode:
    decoded_text: Optional[str]
    raw_full_ids: Optional[List[int]]


def reconstruct_for_corpus(path, scorer, special_ids, sep_id, batch_size=32):
    with open(path) as f:
        data = json.load(f)
    records = data["records"]
    results = []
    texts_batch, idx_batch = [], []

    def flush():
        if not texts_batch:
            return
        nlls = scorer.mean_nll_batch(texts_batch)
        for local_i, global_i in enumerate(idx_batch):
            rec = records[global_i]
            episode = _StandInEpisode(decoded_text=rec["decoded_text"], raw_full_ids=rec["raw_full_ids"])
            r = compute_lm1b_quality_entropy_floor_reward(
                episode, _SingleNllScorer(nlls[local_i]), special_ids, sep_id=sep_id,
                lambda_h=DEFAULT_LAMBDA_H, h_floor=DEFAULT_H_FLOOR, lambda_rep4=DEFAULT_LAMBDA_REP4,
            )
            r["sample_id"] = global_i
            r["available"] = True
            results.append(r)
        texts_batch.clear()
        idx_batch.clear()

    for i, rec in enumerate(records):
        if "raw_full_ids" not in rec or "decoded_text" not in rec:
            results.append({"sample_id": i, "available": False, "reason": "missing raw_full_ids/decoded_text"})
            continue
        texts_batch.append(rec["decoded_text"] or "")
        idx_batch.append(i)
        if len(texts_batch) >= batch_size:
            flush()
    flush()
    results.sort(key=lambda r: r["sample_id"])
    return results


class _SingleNllScorer:
    """Thin stand-in exposing exactly `mean_nll_batch([text]) -> [nll]`,
    letting us batch the REAL GPT-2-small NLL computation (the expensive
    part) outside the per-sample call while still calling the real,
    unmodified `compute_lm1b_quality_entropy_floor_reward` per sample for
    the entropy/rep4/formula logic."""

    def __init__(self, nll):
        self._nll = nll

    def mean_nll_batch(self, texts):
        return [self._nll]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=None, help="subset of manifest policies; default: all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest-path", default=MANIFEST_PATH,
                         help="P14i Phase B reuses this script for the 2 new position-bias arms via "
                              "--manifest-path outputs/p14i/phase_b_reward/manifest_9policy.json; "
                              "default reproduces Phase A's own invocation unchanged.")
    parser.add_argument("--out-dir", default=OUT_DIR,
                         help="P14i Phase B writes to outputs/p14i/phase_b_reward/per_corpus for the 2 "
                              "new arms only (the 7 original policies' reconstructed_reward.json are "
                              "reused verbatim from Phase A, never regenerated); default unchanged.")
    args = parser.parse_args()

    with open(args.manifest_path) as f:
        manifest = json.load(f)["policies"]

    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    special_ids = resolve_special_ids_including_unk(bert_tokenizer)
    sep_id = getattr(bert_tokenizer, "sep_token_id", None)
    scorer = Gpt2SmallScorer(device=args.device, model_name="gpt2")

    policies = args.policies or list(manifest.keys())
    for policy in policies:
        entry = manifest[policy]
        if entry["format"] != "json":
            print(f"{policy}: SKIP (format={entry['format']}, raw_full_ids unavailable)")
            continue
        results = reconstruct_for_corpus(entry["path"], scorer, special_ids, sep_id)
        n_avail = sum(1 for r in results if r["available"])
        mean_reward = sum(r["reward"] for r in results if r["available"]) / max(n_avail, 1)
        print(f"{policy}: {n_avail}/{len(results)} available, mean_reward={mean_reward:.4f}")
        os.makedirs(f"{args.out_dir}/{policy}", exist_ok=True)
        with open(f"{args.out_dir}/{policy}/reconstructed_reward.json", "w") as f:
            json.dump({"policy": policy, "n_available": n_avail, "n_total": len(results),
                       "mean_reward": mean_reward, "records": results}, f, indent=2)


if __name__ == "__main__":
    main()
