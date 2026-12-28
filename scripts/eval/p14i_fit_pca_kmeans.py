"""P14i Phase A: fit a frozen PCA(64)+K-means(64) feature-cluster model on
real LM1B training sentences (plain text, raw Arrow IPC shard -- NOT the
packed/BERT-tokenized TEST split used for MAUVE references), for the
offline distributional-reward validation. Never touches MAUVE
features/references/values. Row ranges are disjoint from a prior task's
already-consumed `[0,50000)` of the same shard, and from each other:

  fit (PCA+K-means):        rows [50000, 90000)   (40,000)
  real cluster frequency:   rows [90000, 100000)  (10,000)
  real-text sanity check:   rows [100000, 101000) (1,000)
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np
import pyarrow as pa
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from src.rl.budget_rewards import Gpt2SmallScorer
from src.rl.density_features import decode_like_generation, extract_last_token_hidden_batch

SHARD_PATH = (
    "/scratch/khiem.tran@ad.wsu.edu/datasets/billion-word-benchmark___lm1b/plain_text/1.0.0/"
    "694f4d1f8a28b4eefe3151693c199fd216ab51c4f947fd5b007abe4d774b79e0/lm1b-train-00000-of-00009.arrow"
)
FIT_RANGE = (50_000, 90_000)
FREQ_RANGE = (90_000, 100_000)
SANITY_RANGE = (100_000, 101_000)
N_CLUSTERS = 64
PCA_DIM = 64
SEED = 14100
OUT_DIR = "outputs/p14i/phase_a"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_text_rows(path: str, lo: int, hi: int) -> list:
    with pa.memory_map(path, "r") as source:
        reader = pa.ipc.open_stream(source)
        table = reader.read_all()
    col_names = table.column_names
    text_col = "text" if "text" in col_names else col_names[0]
    return table.column(text_col).to_pylist()[lo:hi]


def preprocess_real_texts(sentences: list, bert_tokenizer) -> list:
    """Identical preprocessing to generated samples: BERT-encode -> BERT-
    decode with skip_special_tokens=True -- see density_features.decode_like_generation."""
    out = []
    for s in sentences:
        ids = bert_tokenizer.encode(s)
        out.append(decode_like_generation(bert_tokenizer, ids))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    scorer = Gpt2SmallScorer(device=args.device, model_name="gpt2")

    shard_sha = sha256_file(SHARD_PATH)
    print(f"shard sha256: {shard_sha}")

    # --- fit ---
    fit_sentences = load_text_rows(SHARD_PATH, *FIT_RANGE)
    fit_texts = preprocess_real_texts(fit_sentences, bert_tokenizer)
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

    provenance = {
        "source_file": SHARD_PATH, "source_file_sha256": shard_sha,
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

    def assign_clusters(features):
        valid = ~np.isnan(features).any(axis=1)
        clusters = np.full(features.shape[0], -1, dtype=int)
        if valid.any():
            scaled = scaler.transform(features[valid])
            projected = pca.transform(scaled)
            clusters[valid] = kmeans.predict(projected)
        return clusters

    # --- real cluster frequency estimate ---
    freq_sentences = load_text_rows(SHARD_PATH, *FREQ_RANGE)
    freq_texts = preprocess_real_texts(freq_sentences, bert_tokenizer)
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
    print(f"freq estimate: {len(freq_texts)} rows, N_real(valid)={N_real}, {sum(fi for fi in freq_feat['is_empty'])} empty")

    # --- real-text sanity check ---
    sanity_sentences = load_text_rows(SHARD_PATH, *SANITY_RANGE)
    sanity_texts = preprocess_real_texts(sanity_sentences, bert_tokenizer)
    sanity_feat = extract_last_token_hidden_batch(scorer, sanity_texts)
    sanity_clusters = assign_clusters(sanity_feat["features"])
    np.savez(f"{OUT_DIR}/features/real_sanity_1000.npz", features=sanity_feat["features"],
             is_empty=sanity_feat["is_empty"], clusters=sanity_clusters)
    with open(f"{OUT_DIR}/pca_kmeans/real_sanity_cluster_assignments.json", "w") as f:
        json.dump({"clusters": sanity_clusters.tolist(), "is_empty": sanity_feat["is_empty"]}, f, indent=2)
    print(f"sanity: {len(sanity_texts)} rows, {sum(sanity_feat['is_empty'])} empty")

    print("DONE")


if __name__ == "__main__":
    main()
