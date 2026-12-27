"""P14h Phase 1: merge an arm's atomic shards into one
`{"samples": [...], "records": [...], "metadata": {...}}` file in the exact
schema `compute_gen_ppl.py`/`compute_gen_ppl_flm.py`/`robust_mauve_bootstrap.py`
already expect, so none of those scoring scripts need any changes."""
import argparse
import json
import os
import statistics as st

from scripts.eval.p14h_shards import read_shard_index, shard_dir

ROOT = "outputs/p14h/phase1"


def merge_arm(root: str, arm: str, output_path: str) -> dict:
    index = read_shard_index(root, arm)
    all_records = []
    for filename, entry in sorted(index.items(), key=lambda kv: kv[1]["lo"]):
        with open(os.path.join(shard_dir(root, arm), filename)) as f:
            shard = json.load(f)
        all_records.extend(shard["records"])
    all_records.sort(key=lambda r: r["sample_id"])
    assert [r["sample_id"] for r in all_records] == list(range(1000)), f"arm={arm}: sample_ids are not exactly 0..999"

    samples = [r["decoded_text"] for r in all_records]
    num_empty = sum(1 for r in all_records if not r["decoded_text"].strip())
    # Pull shard-level metadata (architecture/policy/H/window/etc.) from the first shard file itself.
    first_filename = sorted(index.items(), key=lambda kv: kv[1]["lo"])[0][0]
    with open(os.path.join(shard_dir(root, arm), first_filename)) as f:
        first_shard = json.load(f)
    metadata = {
        "arm": arm,
        "num_samples_requested": 1000, "num_samples_attempted": len(all_records), "num_empty_decoded": num_empty,
        "base_seed": first_shard.get("base_seed"),
        "generator_checkpoint_sha256": first_shard.get("generator_checkpoint_sha256"),
        "policy_checkpoint_path": first_shard.get("policy_checkpoint_path"),
        "architecture": first_shard.get("architecture"), "rollout_mode": first_shard.get("rollout_mode"),
        "H": first_shard.get("H"), "window": first_shard.get("window"),
        "feature_schema": first_shard.get("feature_schema"),
        "mean_nfe": st.mean(r["nfe"] for r in all_records),
        "sources": sorted(set(r["source"] for r in all_records)),
    }
    output = {"samples": samples, "records": all_records, "metadata": metadata}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tmp = output_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(output, f, indent=2)
    os.replace(tmp, output_path)
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["step0", "mlp_step600", "transformer_step700", "native"])
    args = parser.parse_args()
    for arm in args.arms:
        output_path = os.path.join(ROOT, arm, f"{arm}_n1000.json")
        meta = merge_arm(ROOT, arm, output_path)
        print(f"[{arm}] merged -> {output_path}  mean_nfe={meta['mean_nfe']:.1f}")


if __name__ == "__main__":
    main()
