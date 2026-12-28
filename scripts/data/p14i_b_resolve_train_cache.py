"""P14i Phase B: resolve (or build, if missing) a packed LM1B TRAIN cache for
the corrected distributional-reward reference distribution, and validate its
format against the Stage-1 packer's own invariants.

The canonical train cache (`configs/dataset/lm1b_train_setflow_packed.yaml`,
originally `/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_train_bs128_packed_setflow.dat`)
no longer exists on disk -- confirmed, the whole `mdlm/` directory is gone.
Only the raw train Arrow shards survive. Rather than repacking all 9 shards
(30.3M sentences, ~17 min, 7.1M rows) for a diagnostic that only needs 51,000
disjoint rows, this builds a new cache from shard 0 alone (~3.37M sentences,
~790k rows -- a documented subset, never written to the canonical full-cache
path, so it can never be mistaken for the complete official train cache).
"""
import json
import os
import subprocess
import sys

from datasets import load_from_disk

RAW_SHARD_0 = (
    "/scratch/khiem.tran@ad.wsu.edu/datasets/billion-word-benchmark___lm1b/plain_text/1.0.0/"
    "694f4d1f8a28b4eefe3151693c199fd216ab51c4f947fd5b007abe4d774b79e0/lm1b-train-00000-of-00009.arrow"
)
OUTPUT_PATH = "/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_data/lm1b_train_shard0_bs128_packed_setflow.dat"
BUILD_SCRIPT = os.path.join(os.path.dirname(__file__), "build_setflow_packed_lm1b.py")

CLS_ID = 101
SEP_ID = 102


def build_if_missing():
    if os.path.isdir(OUTPUT_PATH):
        print(f"cache already exists at {OUTPUT_PATH}, skipping build")
        return
    assert os.path.exists(RAW_SHARD_0), f"raw train shard not found: {RAW_SHARD_0}"
    cmd = [
        sys.executable, BUILD_SCRIPT,
        "--raw-arrow-glob", RAW_SHARD_0,
        "--output-path", OUTPUT_PATH,
        "--tokenizer", "bert-base-uncased",
        "--length", "128",
    ]
    print("building packed train cache (shard 0 only):", " ".join(cmd))
    subprocess.run(cmd, check=True)


def validate_format(dataset):
    n = len(dataset)
    n_check = min(n, 20000)  # full pass is cheap (int comparisons only), but cap for safety
    bad_cls = bad_sep = bad_len = bad_pad = 0
    multi_sentence = 0
    sep_counts = []
    for i in range(n_check):
        row = dataset[i]
        ids = row["input_ids"]
        mask = row["attention_mask"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if hasattr(mask, "tolist"):
            mask = mask.tolist()
        if len(ids) != 128:
            bad_len += 1
        if ids[0] != CLS_ID:
            bad_cls += 1
        if ids[-1] != SEP_ID:
            bad_sep += 1
        if any(m != 1 for m in mask):
            bad_pad += 1
        interior_sep = sum(1 for t in ids[1:-1] if t == SEP_ID)
        sep_counts.append(interior_sep)
        if interior_sep >= 1:  # >=1 interior SEP means >=2 sentences packed in this row
            multi_sentence += 1

    report = {
        "n_total_rows": n, "n_checked": n_check,
        "bad_cls_count": bad_cls, "bad_sep_count": bad_sep,
        "bad_length_count": bad_len, "bad_padding_count": bad_pad,
        "fraction_multi_sentence": multi_sentence / n_check,
        "mean_interior_sep_count": sum(sep_counts) / n_check,
    }
    assert bad_cls == 0, f"{bad_cls} rows have CLS != position 0"
    assert bad_sep == 0, f"{bad_sep} rows have SEP != last position"
    assert bad_len == 0, f"{bad_len} rows have length != 128"
    assert bad_pad == 0, f"{bad_pad} rows have non-1 attention_mask (unexpected padding)"
    return report


def main():
    build_if_missing()
    dataset = load_from_disk(OUTPUT_PATH)
    report = validate_format(dataset)
    report["output_path"] = OUTPUT_PATH
    provenance_path = f"{OUTPUT_PATH}.provenance.json"
    if os.path.exists(provenance_path):
        with open(provenance_path) as f:
            report["build_provenance"] = json.load(f)
    print(json.dumps(report, indent=2))

    out_path = "outputs/p14i/phase_b_reward/pca_kmeans/train_cache_validation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"ALL FORMAT CHECKS PASSED, wrote {out_path}")


if __name__ == "__main__":
    main()
