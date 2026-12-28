"""P14i Phase A: rolling-history density-ratio scoring, per corpus independently.
Fixed shuffle order; FIFO history capped at 1024 records; groups of 8 are scored
against history FROZEN for the whole group, then inserted afterward. The first
256 records (32 groups) are warmup: inserted into history but NOT scored at all
(no sample is ever scored against a history that includes itself). Since every
corpus here has exactly 1000 records, history only ever reaches 744 -- the
1024-cap eviction branch is implemented but never exercised by real data; this
limitation is reported, not hidden. Never touches MAUVE features/references/
values. Reuses the same frozen PCA/K-means model and real P_k as the two-fold
script.
"""
import argparse
import json
import math
import os
from collections import Counter, deque

import numpy as np

from p14i_score_corpus_twofold import (
    MANIFEST_PATH,
    N_CLUSTERS,
    PCA_KMEANS_PATH,
    REAL_P_PATH,
    assign_clusters,
    get_or_compute_features,
    load_cluster_model,
)
from src.rl.budget_rewards import Gpt2SmallScorer

GROUP_SIZE = 8
WARMUP_RECORDS = 256
HISTORY_CAP = 1024
OUT_DIR = "outputs/p14i/phase_a/per_corpus"


def rolling_score(clusters, P, seed=0):
    n = len(clusters)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)

    history = deque(maxlen=HISTORY_CAP)
    history_counts = Counter()

    per_sample_raw = {}
    per_sample_clipped = {}
    group_records = []  # one entry per scored group: {"indices":[...], "scores":[...]}
    n_scored = 0
    n_warmup = 0
    max_history_len_seen = 0

    for start in range(0, n, GROUP_SIZE):
        group_idx = order[start:start + GROUP_SIZE]
        is_warmup = start < WARMUP_RECORDS

        if not is_warmup and len(history) > 0:
            # freeze Q for the whole group
            N_hist = len(history)
            Q = {k: (history_counts.get(k, 0) + 1) / (N_hist + N_CLUSTERS) for k in range(N_CLUSTERS)}
            group_scores = []
            for idx in group_idx:
                k = int(clusters[idx])
                raw = math.log(P[k] / Q[k])
                clipped = max(-2.0, min(2.0, raw))
                per_sample_raw[int(idx)] = raw
                per_sample_clipped[int(idx)] = clipped
                group_scores.append(raw)
            group_records.append({
                "group_start": int(start), "indices": [int(i) for i in group_idx],
                "n_history": N_hist, "scores_raw": group_scores,
                "within_group_mean": sum(group_scores) / len(group_scores),
                "within_group_std": float(np.std(group_scores)),
            })
            n_scored += len(group_idx)
        else:
            n_warmup += len(group_idx)

        # insert AFTER scoring
        for idx in group_idx:
            k = int(clusters[idx])
            if len(history) == HISTORY_CAP:
                evicted = history[0]
                history_counts[evicted] -= 1
            history.append(k)
            history_counts[k] += 1
        max_history_len_seen = max(max_history_len_seen, len(history))

    return {
        "per_sample_raw": per_sample_raw, "per_sample_clipped": per_sample_clipped,
        "group_records": group_records, "n_scored": n_scored, "n_warmup": n_warmup,
        "max_history_len_seen": max_history_len_seen,
        "history_cap_ever_exercised": max_history_len_seen >= HISTORY_CAP,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--device", default="cuda:0")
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
        cache_path = f"outputs/p14i/phase_a/features/corpus_{policy}_n1000.npz"
        features = get_or_compute_features(entry["path"], scorer, cache_path)
        clusters = assign_clusters(model, features)
        valid_mask = clusters >= 0
        clusters_valid = clusters[valid_mask]
        n_unassigned = int((~valid_mask).sum())

        result = rolling_score(clusters_valid, P, seed=0)
        all_raw = list(result["per_sample_raw"].values())
        all_clipped = list(result["per_sample_clipped"].values())

        summary = {
            "policy": policy, "n_total_records": len(clusters), "n_unassigned": n_unassigned,
            "n_scored": result["n_scored"], "n_warmup_unscored": result["n_warmup"],
            "mean_R_dist_clipped": sum(all_clipped) / len(all_clipped) if all_clipped else None,
            "mean_R_dist_unclipped": sum(all_raw) / len(all_raw) if all_raw else None,
            "max_history_len_seen": result["max_history_len_seen"],
            "history_cap_ever_exercised": result["history_cap_ever_exercised"],
            "n_groups_scored": len(result["group_records"]),
            "within_group_std_mean": float(np.mean([g["within_group_std"] for g in result["group_records"]])) if result["group_records"] else None,
        }
        os.makedirs(f"{OUT_DIR}/{policy}", exist_ok=True)
        with open(f"{OUT_DIR}/{policy}/rolling_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(f"{OUT_DIR}/{policy}/rolling_groups.json", "w") as f:
            json.dump({"policy": policy, "groups": result["group_records"]}, f, indent=2)
        print(f"{policy}: mean_R_dist(clipped)={summary['mean_R_dist_clipped']:.4f} "
              f"n_scored={summary['n_scored']} history_cap_exercised={summary['history_cap_ever_exercised']} "
              f"unassigned={n_unassigned}")


if __name__ == "__main__":
    main()
