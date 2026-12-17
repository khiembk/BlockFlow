#!/usr/bin/env python
"""P10: rescores every ALREADY-COMPLETED P9 milestone's saved samples with
`gen_ppl_flm_compatible` (scripts/eval/compute_gen_ppl_flm.py), without
regenerating anything. Adds the new field to each manifest entry; leaves
every existing field (gen_ppl, ppl_summary, mauve, samples_metadata, ...)
byte-for-byte untouched.
"""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from scripts.eval.compute_gen_ppl_flm import compute_gen_ppl_flm_compatible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source-tokenizer", default="bert-base-uncased")
    parser.add_argument("--eval-model-name", default="gpt2-large")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--reference-group-size", type=int, default=32)
    parser.add_argument("--scoring-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute even if gen_ppl_flm_compatible is already present.",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest_path)
    manifest = json.loads(manifest_path.read_text())
    source_tokenizer = AutoTokenizer.from_pretrained(args.source_tokenizer)
    run_dir = Path(args.run_dir)

    for result in manifest["results"]:
        if result.get("status") != "completed":
            print(f"[batch {result['batch']}] skip (status={result.get('status')})")
            continue
        if "gen_ppl_flm_compatible" in result and not args.force:
            print(f"[batch {result['batch']}] already rescored, skipping")
            continue

        samples_path = Path(result["samples_path"])
        data = json.loads(samples_path.read_text())
        records = data["records"]
        raw_full_ids_list = [r["raw_full_ids"] for r in records]

        flm_result = compute_gen_ppl_flm_compatible(
            raw_full_ids_list,
            source_tokenizer,
            eval_model_name=args.eval_model_name,
            max_length=args.max_length,
            reference_group_size=args.reference_group_size,
            scoring_batch_size=args.scoring_batch_size,
            device=args.device,
        )

        step_dir = run_dir / "eval" / f"step_{result['batch']:07d}"
        flm_ppl_path = step_dir / "ppl_flm.json"
        flm_ppl_path.write_text(json.dumps(flm_result, indent=2) + "\n")

        result["gen_ppl_flm_compatible"] = flm_result["gen_ppl_flm_compatible"]
        result["gen_ppl_flm_compatible_summary"] = flm_result
        result["ppl_flm_path"] = str(flm_ppl_path)

        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"[batch {result['batch']}] gen_ppl={result['ppl_summary']['gen_ppl']:.2f} "
            f"gen_ppl_flm_compatible={flm_result['gen_ppl_flm_compatible']:.2f} "
            f"(n={flm_result['num_samples_scored']})"
        )

    print(f"Updated manifest at {manifest_path}")


if __name__ == "__main__":
    main()
