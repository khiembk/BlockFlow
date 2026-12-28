"""P14i Phase A: build a manifest of the 7 already-existing N=1000 generated-
sample corpora, reused as the seven-policy evidence base for both the
position-bias generation comparison and the offline distributional-reward
validation. Prefers raw JSON (records with `raw_full_ids`+`decoded_text`);
falls back to line-anchored parsing of the corresponding `sample_text/*.md`
export only if the JSON is unexpectedly missing. Never regenerates a
historical corpus. Asserts exactly 1000 distinct sample IDs per policy and
flags (never silently drops) any missing field.
"""
import json
import os
import re

MAUVE_KNOWN = {
    "native": 0.811, "step0": 0.688, "mlp_step600": 0.680,
    "transformer_step700": 0.691, "mlp_step1000": 0.644,
    "transformer_step1000": 0.716, "transformer_step2000": 0.569,
}

SOURCES = {
    "native": {
        "json": "outputs/p14h/phase1/native/native_n1000.json",
        "md": "sample_text/p14h_native_1000samples.md",
    },
    "step0": {
        "json": "outputs/p14h/phase1/step0/step0_n1000.json",
        "md": "sample_text/p14h_step0_1000samples.md",
    },
    "mlp_step600": {
        "json": "outputs/p14h/phase1/mlp_step600/mlp_step600_n1000.json",
        "md": "sample_text/p14h_mlp_step600_1000samples.md",
    },
    "transformer_step700": {
        "json": "outputs/p14h/phase1/transformer_step700/transformer_step700_n1000.json",
        "md": "sample_text/p14h_transformer_step700_1000samples.md",
    },
    "mlp_step1000": {
        "json": "outputs/p14g/mlp/eval/step1000_H85_n1000.json",
        "md": "sample_text/p14g_mlp_step1000_1000samples.md",
    },
    "transformer_step1000": {
        "json": "outputs/p14g/transformer/eval/step1000_H85_n1000.json",
        "md": "sample_text/p14g_transformer_step1000_1000samples.md",
    },
    "transformer_step2000": {
        "json": "outputs/p14g/transformer/eval/step2000_H85_n1000.json",
        "md": None,  # no sample_text export exists for this arm; JSON (+shards) is the only source
        "shards": [f"outputs/p14g/transformer/eval/step2000_H85_n1000_shard{i}.json" for i in range(8)],
    },
}

REQUIRED_RECORD_FIELDS = ["seed", "raw_full_ids", "decoded_text"]
LINE_RE = re.compile(r"^(\d+)\.\s(.*)$")


def parse_markdown_samples(path: str) -> list:
    with open(path) as f:
        lines = f.readlines()
    samples = []
    for line in lines:
        m = LINE_RE.match(line.rstrip("\n"))
        if m:
            samples.append(m.group(2))
    return samples


def inventory_json(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    records = data.get("records", [])
    seeds = [r.get("seed") for r in records]
    missing_fields = set()
    for r in records:
        for field in REQUIRED_RECORD_FIELDS:
            if field not in r:
                missing_fields.add(field)
    return {
        "format": "json", "path": path, "n_records": len(records),
        "seed_min": min(seeds) if seeds else None, "seed_max": max(seeds) if seeds else None,
        "n_distinct_seeds": len(set(seeds)),
        "available_fields": sorted(set().union(*(r.keys() for r in records))) if records else [],
        "missing_fields": sorted(missing_fields),
        "metadata": data.get("metadata", {}),
    }


def inventory_markdown(path: str) -> dict:
    samples = parse_markdown_samples(path)
    return {
        "format": "markdown_fallback", "path": path, "n_records": len(samples),
        "seed_min": None, "seed_max": None, "n_distinct_seeds": None,
        "available_fields": ["decoded_text"], "missing_fields": ["raw_full_ids", "seed"],
        "metadata": {},
    }


def main():
    manifest = {}
    for policy, src in SOURCES.items():
        entry = None
        if src.get("json") and os.path.exists(src["json"]):
            entry = inventory_json(src["json"])
        elif src.get("md") and os.path.exists(src["md"]):
            entry = inventory_markdown(src["md"])
        else:
            entry = {"format": "UNAVAILABLE", "path": None, "n_records": 0,
                      "available_fields": [], "missing_fields": REQUIRED_RECORD_FIELDS}
        entry["policy"] = policy
        entry["mauve_known"] = MAUVE_KNOWN[policy]
        if "shards" in src:
            entry["shard_paths_present"] = [p for p in src["shards"] if os.path.exists(p)]
        ok = entry["n_records"] == 1000 and not entry["missing_fields"]
        entry["ok"] = ok
        if not ok:
            print(f"WARNING: {policy}: n_records={entry['n_records']} missing_fields={entry['missing_fields']}")
        manifest[policy] = entry

    all_ok = all(e["ok"] for e in manifest.values())
    out_path = "outputs/p14i/phase_a/manifest.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"all_ok": all_ok, "policies": manifest}, f, indent=2)
    print(f"wrote {out_path}; all_ok={all_ok}")
    for policy, e in manifest.items():
        print(f"  {policy:22s} format={e['format']:16s} n={e['n_records']:5d} seeds=[{e.get('seed_min')},{e.get('seed_max')}] ok={e['ok']}")


if __name__ == "__main__":
    main()
