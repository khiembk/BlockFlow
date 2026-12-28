"""P14i Phase B: rolling-history density-ratio scoring, corrected.

Per-sample clip-then-store was already correct in Phase A's rolling script
(no change needed to that core logic). Adds: clipped within-group mean/std
alongside the existing raw ones, fraction-clipped-at-each-bound reporting,
and a run against the independent packed-real SANITY set (1000 held-out real
rows from the Part 1 fit, never used for fitting P_k or the cluster model) --
if the reward is well-calibrated, real text scored against real-text history
should land close to 0, a genuine sanity check Phase A never had access to.

Same mechanism as Phase A: fixed shuffle order, FIFO history capped at 1024,
groups of 8 scored against history FROZEN for the whole group then inserted
after. First 256 records (32 groups) are warmup: inserted but never scored.
Every real corpus here is still only 1000 records, so the 1024-cap eviction
branch is still never exercised by real data (reported, not hidden) -- it is
exercised instead by a synthetic >1024-record stream in the new pytest suite.
"""
import argparse
import json
import math
import os
from collections import Counter, deque

import numpy as np

from scripts.eval.p14i_b_common import (
    MANIFEST_PATH,
    N_CLUSTERS,
    REAL_P_PATH,
    assign_clusters,
    get_or_verify_features,
    load_cluster_model,
)
from src.rl.budget_rewards import Gpt2SmallScorer
from src.rl.density_features import extract_last_token_hidden_batch

GROUP_SIZE = 8
WARMUP_RECORDS = 256
HISTORY_CAP = 1024
OUT_DIR = "outputs/p14i/phase_b_reward/per_corpus"
SANITY_TEXTS_PATH = "outputs/p14i/phase_b_reward/pca_kmeans/real_sanity_texts.json"
SANITY_CLUSTERS_PATH = "outputs/p14i/phase_b_reward/pca_kmeans/real_sanity_cluster_assignments.json"
CLIP_LO, CLIP_HI = -2.0, 2.0


def clip(v):
    return max(CLIP_LO, min(CLIP_HI, v))


def fifo_insert(history, history_counts, cluster_id):
    """Extracted for direct testability of the eviction branch (never
    exercised by any real 1000-record corpus here; exercised by a synthetic
    >1024-record stream in tests/test_p14i_reward_fix.py). `history` is a
    `deque(maxlen=HISTORY_CAP)` -- inserting past capacity silently drops the
    oldest element from `history` itself, but `history_counts` (a plain
    `Counter`, no maxlen) must be decremented explicitly or it would silently
    retain stale counts for evicted cluster ids forever."""
    if len(history) == history.maxlen:
        evicted = history[0]
        history_counts[evicted] -= 1
    history.append(cluster_id)
    history_counts[cluster_id] += 1


def rolling_score(clusters, P, seed=0):
    n = len(clusters)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)

    history = deque(maxlen=HISTORY_CAP)
    history_counts = Counter()

    per_sample_raw = {}
    per_sample_clipped = {}
    group_records = []
    n_scored = 0
    n_warmup = 0
    max_history_len_seen = 0
    n_below_lo = n_above_hi = n_total_scores = 0

    for start in range(0, n, GROUP_SIZE):
        group_idx = order[start:start + GROUP_SIZE]
        is_warmup = start < WARMUP_RECORDS

        if not is_warmup and len(history) > 0:
            N_hist = len(history)
            Q = {k: (history_counts.get(k, 0) + 1) / (N_hist + N_CLUSTERS) for k in range(N_CLUSTERS)}
            group_scores_raw, group_scores_clipped = [], []
            for idx in group_idx:
                k = int(clusters[idx])
                raw = math.log(P[k] / Q[k])
                clipped = clip(raw)
                per_sample_raw[int(idx)] = raw
                per_sample_clipped[int(idx)] = clipped
                group_scores_raw.append(raw)
                group_scores_clipped.append(clipped)
                n_total_scores += 1
                if raw < CLIP_LO:
                    n_below_lo += 1
                elif raw > CLIP_HI:
                    n_above_hi += 1
            group_records.append({
                "group_start": int(start), "indices": [int(i) for i in group_idx],
                "n_history": N_hist, "scores_raw": group_scores_raw, "scores_clipped": group_scores_clipped,
                "within_group_mean_raw": sum(group_scores_raw) / len(group_scores_raw),
                "within_group_std_raw": float(np.std(group_scores_raw)),
                "within_group_mean_clipped": sum(group_scores_clipped) / len(group_scores_clipped),
                "within_group_std_clipped": float(np.std(group_scores_clipped)),
            })
            n_scored += len(group_idx)
        else:
            n_warmup += len(group_idx)

        for idx in group_idx:
            k = int(clusters[idx])
            fifo_insert(history, history_counts, k)
        max_history_len_seen = max(max_history_len_seen, len(history))

    fraction_clipped = {
        "below_lo": n_below_lo / n_total_scores if n_total_scores else None,
        "above_hi": n_above_hi / n_total_scores if n_total_scores else None,
        "total": (n_below_lo + n_above_hi) / n_total_scores if n_total_scores else None,
    }
    return {
        "per_sample_raw": per_sample_raw, "per_sample_clipped": per_sample_clipped,
        "group_records": group_records, "n_scored": n_scored, "n_warmup": n_warmup,
        "max_history_len_seen": max_history_len_seen,
        "history_cap_ever_exercised": max_history_len_seen >= HISTORY_CAP,
        "fraction_clipped": fraction_clipped,
    }


def summarize(policy, clusters, n_unassigned, result):
    all_raw = list(result["per_sample_raw"].values())
    all_clipped = list(result["per_sample_clipped"].values())
    groups = result["group_records"]
    return {
        "policy": policy, "n_total_records": len(clusters), "n_unassigned": n_unassigned,
        "n_scored": result["n_scored"], "n_warmup_unscored": result["n_warmup"],
        "mean_R_dist_clipped": sum(all_clipped) / len(all_clipped) if all_clipped else None,
        "mean_R_dist_raw": sum(all_raw) / len(all_raw) if all_raw else None,
        "max_history_len_seen": result["max_history_len_seen"],
        "history_cap_ever_exercised": result["history_cap_ever_exercised"],
        "fraction_clipped": result["fraction_clipped"],
        "n_groups_scored": len(groups),
        "within_group_std_mean_raw": float(np.mean([g["within_group_std_raw"] for g in groups])) if groups else None,
        "within_group_std_mean_clipped": float(np.mean([g["within_group_std_clipped"] for g in groups])) if groups else None,
    }


def score_and_write(policy, clusters, n_unassigned, P, out_dir):
    result = rolling_score(clusters, P, seed=0)
    summary = summarize(policy, clusters, n_unassigned, result)
    os.makedirs(f"{out_dir}/{policy}", exist_ok=True)
    with open(f"{out_dir}/{policy}/rolling_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(f"{out_dir}/{policy}/rolling_groups.json", "w") as f:
        json.dump({"policy": policy, "groups": result["group_records"]}, f, indent=2)
    print(f"{policy}: mean_R_dist(clipped)={summary['mean_R_dist_clipped']:.4f} raw={summary['mean_R_dist_raw']:.4f} "
          f"n_scored={summary['n_scored']} frac_clipped={summary['fraction_clipped']['total']:.3f} "
          f"history_cap_exercised={summary['history_cap_ever_exercised']} unassigned={n_unassigned}")
    return summary


def score_sanity_set(model, P, out_dir):
    """Scores the independent packed-real sanity set (1000 rows, held out
    from fit/freq) through the identical rolling estimator, as a genuine
    calibration sanity check -- real text scored against real-text history."""
    if not (os.path.exists(SANITY_TEXTS_PATH) and os.path.exists(SANITY_CLUSTERS_PATH)):
        print(f"WARNING: sanity set files not found ({SANITY_TEXTS_PATH}), skipping")
        return None
    with open(SANITY_CLUSTERS_PATH) as f:
        sanity_data = json.load(f)
    clusters = np.array(sanity_data["clusters"])
    n_unassigned = int((clusters < 0).sum())
    clusters_valid = clusters[clusters >= 0]
    return score_and_write("real_sanity_1000", clusters_valid, n_unassigned, P, out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-sanity", action="store_true")
    args = parser.parse_args()

    model = load_cluster_model()
    with open(REAL_P_PATH) as f:
        P = json.load(f)["P"]
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)["policies"]

    scorer = Gpt2SmallScorer(device=args.device, model_name="gpt2")
    policies = args.policies or list(manifest.keys())

    for policy in policies:
        entry = manifest[policy]
        if entry["format"] != "json":
            print(f"{policy}: SKIP (format={entry['format']})")
            continue
        features, _ = get_or_verify_features(policy, entry["path"], scorer, extract_last_token_hidden_batch)
        clusters = assign_clusters(model, features)
        valid_mask = clusters >= 0
        clusters_valid = clusters[valid_mask]
        n_unassigned = int((~valid_mask).sum())
        score_and_write(policy, clusters_valid, n_unassigned, P, OUT_DIR)

    if not args.skip_sanity:
        score_sanity_set(model, P, OUT_DIR)


if __name__ == "__main__":
    main()
