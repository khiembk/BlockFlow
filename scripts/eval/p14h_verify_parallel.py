"""P14h Phase 1: serial-vs-parallel correctness check, run once per arm
before any bulk dispatch. Computes 5 real sample IDs (150-154 -- the first
IDs actually needed fresh, right after the N=150 splice boundary) both
in-process (no pool, direct function call) and through the real multi-GPU
pool, and asserts exact equality of `raw_full_ids`/`nfe`/`num_rounds`/
`decoded_text`. Any mismatch raises immediately and writes a diagnostic
file -- bulk parallel output must never be trusted without this passing
first. On success, the 5 already-computed, verified-correct records are
returned so the caller can fold them into the arm's real shard output
rather than wasting the compute.
"""
import json
import os

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.eval.generate_samples_setflow_budget import (
    _run_native,
    adaptive_trace_to_record,
    run_local_adaptive_record,
)
from scripts.eval.token_diversity import token_diversity_diagnostics

VERIFY_IDS = [150, 151, 152, 153, 154]
BASE_SEED = 2815860
H = 85
W = 16
COMPARE_FIELDS = ("raw_full_ids", "nfe", "num_rounds", "decoded_text")


def _add_common_fields(record, generator_sha256, generator_batch, special_ids):
    record["generator_checkpoint_sha256"] = generator_sha256
    record["generator_batch"] = generator_batch
    record["diagnostics"] = token_diversity_diagnostics(
        raw_full_ids=record["raw_full_ids"], seed_len=1, special_ids=special_ids,
    )
    return record


def verify_local_adaptive(
    arm, model, tokenizer, policy, pool, use_extended_scalars, embedding_enabled,
    generator_sha256, generator_batch, output_dir,
):
    special_ids = resolve_special_ids(tokenizer)
    serial_records = {}
    for sid in VERIFY_IDS:
        seed = BASE_SEED + sid
        rec = run_local_adaptive_record(
            model, tokenizer, seed, H=H, W=W, policy=policy,
            use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
        )
        serial_records[sid] = _add_common_fields(rec, generator_sha256, generator_batch, special_ids)

    seed_pairs = [(BASE_SEED + sid, BASE_SEED + sid + 3_000_000) for sid in VERIFY_IDS]
    policy_state_dict = {k: v.cpu() for k, v in policy.state_dict().items()}
    traces = pool.run_group(policy_state_dict, H, seed_pairs, policy_version=0)
    parallel_records = {}
    for sid, trace in zip(VERIFY_IDS, traces):
        rec = adaptive_trace_to_record(trace, BASE_SEED + sid, H, W, model.num_flow_steps)
        parallel_records[sid] = _add_common_fields(rec, generator_sha256, generator_batch, special_ids)

    return _compare_and_report(arm, serial_records, parallel_records, output_dir)


def verify_native(arm, model, tokenizer, native_pool, generator_sha256, generator_batch, output_dir):
    special_ids = resolve_special_ids(tokenizer)
    serial_records = {}
    for sid in VERIFY_IDS:
        seed = BASE_SEED + sid
        rec = _run_native(model, tokenizer, seed, requested_budget_nfe=None)
        serial_records[sid] = _add_common_fields(rec, generator_sha256, generator_batch, special_ids)

    results = native_pool.run_batch([(sid, BASE_SEED + sid) for sid in VERIFY_IDS])
    parallel_records = {
        sid: _add_common_fields(results[sid], generator_sha256, generator_batch, special_ids)
        for sid in VERIFY_IDS
    }

    return _compare_and_report(arm, serial_records, parallel_records, output_dir)


def _compare_and_report(arm, serial_records, parallel_records, output_dir):
    mismatches = []
    for sid in VERIFY_IDS:
        s, p = serial_records[sid], parallel_records[sid]
        for field in COMPARE_FIELDS:
            if s[field] != p[field]:
                mismatches.append({"sample_id": sid, "field": field})
    ok = len(mismatches) == 0
    report = {"arm": arm, "verify_ids": VERIFY_IDS, "ok": ok, "mismatches": mismatches}
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{arm}_{'ok' if ok else 'MISMATCH'}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    if not ok:
        raise RuntimeError(f"Serial-vs-parallel verification FAILED for arm={arm!r}: {mismatches} -- see {path}")
    # The 5 verified-correct records -- fold into the arm's real shard
    # output rather than wasting this compute (they are real IDs 150-154).
    return serial_records
