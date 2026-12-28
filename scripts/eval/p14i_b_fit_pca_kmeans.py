"""P14i Phase B: fit a frozen PCA(64)+K-means(64) feature-cluster model on the
CORRECTED reference distribution -- real, PACKED 128-token LM1B training rows
(multiple concatenated sentences per row, CLS@0, interior+trailing SEP, no
padding), not individual plain-text sentences (Phase A's bug, see
docs/p14i_b_reward_fix.md). Loads via
`src.datasets.preprocessed_dataset.load_preprocessed_dataset` (the project's
own loader convention), never `pa.memory_map`/`pa.ipc` on a raw shard.

Same frozen feature-model design as Phase A (`src/rl/density_features.py`
unchanged; StandardScaler -> PCA(64, seed=14100) -> KMeans(64, seed=14100)) --
only the DATA changes. Never touches the MAUVE test reference
(`blockflow_p14_data/lm1b_test_bs128_packed_setflow.dat`) or any held-out
data. Writes to a NEW tree (`outputs/p14i/phase_b_reward/`); Phase A's
`outputs/p14i/phase_a/pca_kmeans/` and `features/` are never touched.
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np
from datasets import load_from_disk
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from scripts.data.p14i_b_resolve_train_cache import OUTPUT_PATH as TRAIN_CACHE_PATH
from src.rl.budget_rewards import Gpt2SmallScorer
from src.rl.density_features import decode_like_generation, extract_last_token_hidden_batch

FIT_RANGE = (0, 40_000)
FREQ_RANGE = (40_000, 50_000)
SANITY_RANGE = (50_000, 51_000)
N_CLUSTERS = 64
PCA_DIM = 64
SEED = 14100
OUT_DIR = "outputs/p14i/phase_b_reward"

MANIFEST_PATH = "outputs/p14i/phase_b_reward/manifest_9policy.json"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dataset_dir(path: str) -> str:
    """Hashes every data-*.arrow file under a HF save_to_disk() directory,
    matching the dataset-identity-fingerprinting convention already used by
    robust_mauve_bootstrap.py's fingerprint_dataset_path."""
    h = hashlib.sha256()
    for fn in sorted(os.listdir(path)):
        if fn.endswith(".arrow"):
            with open(os.path.join(path, fn), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def load_packed_rows(dataset, lo: int, hi: int) -> list:
    rows = []
    for i in range(lo, hi):
        ids = dataset[i]["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        rows.append(ids)
    return rows


def decode_packed_rows(rows: list, bert_tokenizer) -> list:
    """Decodes each row's FULL 128-token sequence in one shot -- never
    re-splits into sentences or re-encodes individually, preserving exactly
    whatever mid-sentence boundary the Stage-1 packer produced (matches how
    every generated sample's raw_full_ids is decoded, one shot, specials
    stripped)."""
    return [decode_like_generation(bert_tokenizer, ids) for ids in rows]


def sep_stats(rows: list, sep_id: int = 102) -> dict:
    counts = [sum(1 for t in row if t == sep_id) for row in rows]
    return {"mean_sep_count": float(np.mean(counts)), "std_sep_count": float(np.std(counts))}


def decoded_length_stats(texts: list) -> dict:
    lens = [len(t) for t in texts]
    return {"mean_char_length": float(np.mean(lens)), "std_char_length": float(np.std(lens))}


def gpt2_token_length_stats(texts: list, gpt2_tokenizer) -> dict:
    lens = [len(gpt2_tokenizer(t)["input_ids"]) for t in texts if t.strip()]
    if not lens:
        return {"mean_gpt2_token_length": None, "std_gpt2_token_length": None, "n": 0}
    return {"mean_gpt2_token_length": float(np.mean(lens)), "std_gpt2_token_length": float(np.std(lens)), "n": len(lens)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    gpt2_large_tokenizer = AutoTokenizer.from_pretrained("gpt2-large")
    scorer = Gpt2SmallScorer(device=args.device, model_name="gpt2")

    dataset_sha = sha256_dataset_dir(TRAIN_CACHE_PATH)
    print(f"packed train cache sha256: {dataset_sha}")
    dataset = load_from_disk(TRAIN_CACHE_PATH)
    assert len(dataset) >= SANITY_RANGE[1], f"packed cache too small: {len(dataset)} rows"

    # --- fit ---
    fit_rows = load_packed_rows(dataset, *FIT_RANGE)
    fit_texts = decode_packed_rows(fit_rows, bert_tokenizer)
    fit_feat = extract_last_token_hidden_batch(scorer, fit_texts)
    n_empty_fit = sum(fit_feat["is_empty"])
    n_trunc_fit = sum(fit_feat["is_truncated"])
    print(f"fit: {len(fit_texts)} rows, {n_empty_fit} empty, {n_trunc_fit} truncated")
    valid_mask = ~np.isnan(fit_feat["features"]).any(axis=1)
    X_fit = fit_feat["features"][valid_mask]

    scaler = StandardScaler().fit(X_fit)
    X_fit_scaled = scaler.transform(X_fit)
    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(X_fit_scaled)
    X_fit_pca = pca.transform(X_fit_scaled)
    kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=SEED, max_iter=300).fit(X_fit_pca)

    os.makedirs(f"{OUT_DIR}/pca_kmeans", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/features", exist_ok=True)
    np.savez(
        f"{OUT_DIR}/pca_kmeans/pca_kmeans_k64.npz",
        scaler_mean_=scaler.mean_, scaler_scale_=scaler.scale_,
        pca_components_=pca.components_, pca_mean_=pca.mean_,
        pca_explained_variance_ratio_=pca.explained_variance_ratio_,
        kmeans_centroids_=kmeans.cluster_centers_,
    )
    np.savez(f"{OUT_DIR}/features/real_fit_40000.npz", features=fit_feat["features"],
             is_empty=fit_feat["is_empty"], is_truncated=fit_feat["is_truncated"])

    def assign_clusters(features):
        valid = ~np.isnan(features).any(axis=1)
        clusters = np.full(features.shape[0], -1, dtype=int)
        if valid.any():
            scaled = scaler.transform(features[valid])
            projected = pca.transform(scaled)
            clusters[valid] = kmeans.predict(projected)
        return clusters

    # --- real cluster frequency estimate ---
    freq_rows = load_packed_rows(dataset, *FREQ_RANGE)
    freq_texts = decode_packed_rows(freq_rows, bert_tokenizer)
    freq_feat = extract_last_token_hidden_batch(scorer, freq_texts)
    freq_clusters = assign_clusters(freq_feat["features"])
    valid_freq_clusters = freq_clusters[freq_clusters >= 0]
    counts = Counter(valid_freq_clusters.tolist())
    N_real = len(valid_freq_clusters)
    P = [(counts.get(k, 0) + 1) / (N_real + N_CLUSTERS) for k in range(N_CLUSTERS)]
    np.savez(f"{OUT_DIR}/features/real_freq_10000.npz", features=freq_feat["features"],
             is_empty=freq_feat["is_empty"], clusters=freq_clusters)
    with open(f"{OUT_DIR}/pca_kmeans/real_cluster_frequencies_P.json", "w") as f:
        json.dump({"counts": [counts.get(k, 0) for k in range(N_CLUSTERS)], "P": P,
                   "N_real": N_real, "alpha": 1, "num_clusters": N_CLUSTERS}, f, indent=2)
    print(f"freq estimate: {len(freq_texts)} rows, N_real(valid)={N_real}, {sum(freq_feat['is_empty'])} empty")

    # --- real-text sanity check (independent, held out from fit/freq) ---
    sanity_rows = load_packed_rows(dataset, *SANITY_RANGE)
    sanity_texts = decode_packed_rows(sanity_rows, bert_tokenizer)
    sanity_feat = extract_last_token_hidden_batch(scorer, sanity_texts)
    sanity_clusters = assign_clusters(sanity_feat["features"])
    np.savez(f"{OUT_DIR}/features/real_sanity_1000.npz", features=sanity_feat["features"],
             is_empty=sanity_feat["is_empty"], clusters=sanity_clusters)
    with open(f"{OUT_DIR}/pca_kmeans/real_sanity_cluster_assignments.json", "w") as f:
        json.dump({"clusters": sanity_clusters.tolist(), "is_empty": sanity_feat["is_empty"]}, f, indent=2)
    print(f"sanity: {len(sanity_texts)} rows, {sum(sanity_feat['is_empty'])} empty")

    # also persist sanity decoded texts + raw packed ids for the rolling/twofold
    # sanity-set scoring step (Part 3) -- reuses this exact fit/freq/sanity split.
    with open(f"{OUT_DIR}/pca_kmeans/real_sanity_texts.json", "w") as f:
        json.dump({"texts": sanity_texts, "raw_ids": sanity_rows}, f)

    # --- SEP/length/GPT2-token diagnostics: real (packed, decoded) vs. all 9 generated corpora ---
    diagnostics = {
        "real_fit": {**sep_stats(fit_rows), **decoded_length_stats(fit_texts),
                     **gpt2_token_length_stats(fit_texts, gpt2_large_tokenizer)},
    }
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH) as f:
            manifest = json.load(f)["policies"]
        for policy, entry in manifest.items():
            if entry["format"] != "json":
                continue
            with open(entry["path"]) as f:
                corpus = json.load(f)
            texts = corpus["samples"]
            raw_ids_list = [r["raw_full_ids"][1:] for r in corpus["records"]]  # strip seed CLS
            diagnostics[policy] = {**sep_stats(raw_ids_list), **decoded_length_stats(texts),
                                    **gpt2_token_length_stats(texts, gpt2_large_tokenizer)}
    else:
        print(f"WARNING: {MANIFEST_PATH} not found yet, skipping generated-corpus diagnostics "
              f"(run p14i_build_manifest.py --output-path {MANIFEST_PATH} first for full diagnostics)")

    with open(f"{OUT_DIR}/pca_kmeans/sep_length_diagnostics.json", "w") as f:
        json.dump(diagnostics, f, indent=2)

    provenance = {
        "source": "packed LM1B train cache (shard 0 subset)", "source_path": TRAIN_CACHE_PATH,
        "source_sha256": dataset_sha,
        "fit_row_range": list(FIT_RANGE), "freq_row_range": list(FREQ_RANGE), "sanity_row_range": list(SANITY_RANGE),
        "random_state": SEED, "n_clusters": N_CLUSTERS, "pca_dim": PCA_DIM,
        "gpt2_model_name": "gpt2", "bert_tokenizer": "bert-base-uncased",
        "n_fit_rows_total": len(fit_texts), "n_fit_rows_valid": int(valid_mask.sum()),
        "n_fit_empty": int(n_empty_fit), "n_fit_truncated": int(n_trunc_fit),
        "pca_explained_variance_sum": float(pca.explained_variance_ratio_.sum()),
    }
    with open(f"{OUT_DIR}/pca_kmeans/pca_kmeans_provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"PCA explained variance (64 dims): {provenance['pca_explained_variance_sum']:.4f}")
    print("DONE")


if __name__ == "__main__":
    main()
