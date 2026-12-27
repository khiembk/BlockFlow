"""P14h Phase 1: CLI orchestrator for the N=1000 sharded eval launcher.

Per arm, in order (`step0`, `mlp_step600`, `transformer_step700`, `native`):
splice the existing N=150 record file where applicable (verified against
generator sha256 + feature schema before trusting it), bulk-dispatch
whatever sample IDs remain missing through the appropriate persistent-
worker pool (`ParallelRolloutPool` for the two `local_adaptive` arms --
`step0` and `mlp_step600` share ONE pool instance since both are MLP
architecture, swapping weights via `load_state_dict` per dispatch;
`transformer_step700` gets its own pool; `NativeRolloutPool` for `native`),
writing atomic 25-sample shards with resume support, then write a
completion report. Arms are dispatched strictly sequentially -- never two
pools' workers running concurrently -- both because `ParallelRolloutPool.run_group`
is not reentrant and to avoid recreating the documented per-GPU worker
contention risk at the cross-pool level.

Run `scripts/eval/p14h_step0_equivalence_check.py` and
`scripts/eval/p14h_run_bench.py` BEFORE this script -- both are hard
preconditions (equivalence check) or inputs (chosen worker count) this
script assumes are already satisfied/available.
"""
import argparse
import json
import os
import time

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.eval.generate_samples_setflow_budget import adaptive_trace_to_record
from scripts.eval.p14f_acceptance_probe_step400 import load_policy
from scripts.eval.p14h_native_pool import NativeRolloutPool
from scripts.eval.p14h_shards import missing_ids, read_shard_index, splice_n150, write_completion_report, write_shard
from scripts.eval.p14h_verify_parallel import verify_local_adaptive, verify_native
from scripts.eval.token_diversity import token_diversity_diagnostics
from src.rl.parallel_rollout import ParallelRolloutPool
from src.rl.setflow_checkpoint import load_frozen_setflow_generator

ROOT = "outputs/p14h/phase1"
CKPT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
H = 85
W = 16
BASE_SEED = 2815860
SHARD_SIZE = 25

ARMS = {
    "step0": {"policy_checkpoint": "outputs/p14g/mlp/policy_step0.pt", "architecture": "mlp",
              "n150_path": "outputs/p14g/mlp/eval/step0_H85.json"},
    "mlp_step600": {"policy_checkpoint": "outputs/p14g/mlp/policy_step600.pt", "architecture": "mlp",
                     "n150_path": "outputs/p14g/mlp/eval/step600_H85.json"},
    "transformer_step700": {"policy_checkpoint": "outputs/p14g/transformer/policy_step700.pt", "architecture": "transformer",
                             "n150_path": "outputs/p14g/transformer/eval/step700_H85.json"},
    "native": {},
}


def _bulk_dispatch_local_adaptive(arm, pool, policy, use_ext, emb, generator_sha256, special_ids, num_workers, meta):
    ids = missing_ids(ROOT, arm)
    print(f"[{arm}] {len(ids)} missing IDs, dispatching in batches of {num_workers}, shards of {SHARD_SIZE}", flush=True)
    policy_state_dict = {k: v.cpu() for k, v in policy.state_dict().items()}
    done = 0
    t_start = time.time()
    while ids:
        group = ids[:SHARD_SIZE]
        ids = ids[SHARD_SIZE:]
        shard_records = []
        for batch_start in range(0, len(group), num_workers):
            batch = group[batch_start:batch_start + num_workers]
            seed_pairs = [(BASE_SEED + sid, BASE_SEED + sid + 3_000_000) for sid in batch]
            traces = pool.run_group(policy_state_dict, H, seed_pairs, policy_version=0)
            for sid, trace in zip(batch, traces):
                rec = adaptive_trace_to_record(trace, BASE_SEED + sid, H, W, 16)
                rec["generator_checkpoint_sha256"] = generator_sha256
                rec["diagnostics"] = token_diversity_diagnostics(
                    raw_full_ids=rec["raw_full_ids"], seed_len=1, special_ids=special_ids,
                )
                rec["sample_id"] = sid
                rec["source"] = "fresh"
                shard_records.append(rec)
        shard_records.sort(key=lambda r: r["sample_id"])
        lo, hi = shard_records[0]["sample_id"], shard_records[-1]["sample_id"]
        write_shard(ROOT, arm, lo, hi, meta, shard_records)
        done += len(shard_records)
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = len(ids)
        eta_sec = remaining / rate if rate > 0 else float("inf")
        print(f"[{arm}] wrote shard [{lo},{hi}] ({done} done this run, {remaining} remaining, "
              f"{rate:.3f} samples/sec, ETA {eta_sec/60:.1f} min)", flush=True)


def _bulk_dispatch_native(arm, pool, generator_sha256, special_ids, num_workers):
    ids = missing_ids(ROOT, arm)
    print(f"[{arm}] {len(ids)} missing IDs, dispatching in batches of {num_workers}, shards of {SHARD_SIZE}", flush=True)
    meta = {
        "generator_checkpoint_sha256": generator_sha256, "policy_checkpoint_path": None,
        "architecture": None, "rollout_mode": "native", "H": None, "window": None,
        "feature_schema": None, "base_seed": BASE_SEED,
    }
    done = 0
    t_start = time.time()
    while ids:
        group = ids[:SHARD_SIZE]
        ids = ids[SHARD_SIZE:]
        shard_records = []
        for batch_start in range(0, len(group), num_workers):
            batch = group[batch_start:batch_start + num_workers]
            results = pool.run_batch([(sid, BASE_SEED + sid) for sid in batch])
            for sid in batch:
                rec = dict(results[sid])
                rec["generator_checkpoint_sha256"] = generator_sha256
                rec["diagnostics"] = token_diversity_diagnostics(
                    raw_full_ids=rec["raw_full_ids"], seed_len=1, special_ids=special_ids,
                )
                rec["sample_id"] = sid
                rec["source"] = "fresh"
                shard_records.append(rec)
        shard_records.sort(key=lambda r: r["sample_id"])
        lo, hi = shard_records[0]["sample_id"], shard_records[-1]["sample_id"]
        write_shard(ROOT, arm, lo, hi, meta, shard_records)
        done += len(shard_records)
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = len(ids)
        eta_sec = remaining / rate if rate > 0 else float("inf")
        print(f"[{arm}] wrote shard [{lo},{hi}] ({done} done this run, {remaining} remaining, "
              f"{rate:.3f} samples/sec, ETA {eta_sec/60:.1f} min)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-workers", type=int, required=True, help="total workers across 2 GPUs (from p14h_run_bench.py)")
    parser.add_argument("--arms", nargs="+", default=["step0", "mlp_step600", "transformer_step700", "native"])
    args = parser.parse_args()
    num_workers = args.num_workers

    # GPU-resident, not CPU -- this model is also used directly by
    # `verify_local_adaptive`/`verify_native`'s SERIAL reference calls
    # (real 85-round episodes), which must run on the same kind of device
    # the pool workers use, not crawl on CPU for tens of minutes.
    loaded = load_frozen_setflow_generator(checkpoint_path=CKPT, config_path=None, expected_batch=130000, device="cuda:0")
    loaded.model.eval()
    for p in loaded.model.parameters():
        p.requires_grad_(False)
    special_ids = resolve_special_ids(loaded.tokenizer)
    token_embed_dim = loaded.model.backbone.vocab_embed.embedding.shape[-1]
    gen_sha = loaded.checkpoint_sha256

    pools_by_arch = {}

    def get_pool(architecture, use_ext, emb):
        if architecture not in pools_by_arch:
            policy_kwargs = dict(
                token_embed_dim=token_embed_dim, num_scalar_features=15,
                hidden_dim=218 if architecture == "mlp" else 128,
                use_budget_prior=True, residual_blocks=2 if architecture == "mlp" else 0,
                architecture=architecture, transformer_blocks=2, transformer_heads=4, transformer_ffn_dim=512,
            )
            pools_by_arch[architecture] = ParallelRolloutPool(
                num_gpus=2, checkpoint_path=CKPT, config_path=None, expected_batch=130000,
                num_flow_steps=16, time_schedule="uniform_physical", policy_kwargs=policy_kwargs,
                num_workers=num_workers, rollout_mode="local_adaptive", window=W,
                use_extended_scalars=use_ext, embedding_enabled=emb,
            )
        return pools_by_arch[architecture]

    native_pool = None

    for arm in args.arms:
        cfg = ARMS[arm]
        if arm == "native":
            if native_pool is None:
                native_pool = NativeRolloutPool(num_gpus=2, checkpoint_path=CKPT, config_path=None,
                                                 expected_batch=130000, num_workers=num_workers)
            verify_native(arm, loaded.model, loaded.tokenizer, native_pool, gen_sha, loaded.batch,
                          output_dir=f"{ROOT}/verify")
            _bulk_dispatch_native(arm, native_pool, gen_sha, special_ids, num_workers)
        else:
            architecture = cfg["architecture"]
            # Splice N=150 only if not already done (idempotent: skip if shard 0000-0024 already exists).
            if "shard_0000-0024.json" not in read_shard_index(ROOT, arm):
                splice_n150(ROOT, arm, cfg["n150_path"], cfg["policy_checkpoint"], gen_sha, architecture)
            policy, use_ext, emb = load_policy(cfg["policy_checkpoint"], token_embed_dim)
            pool = get_pool(architecture, use_ext, emb)
            verify_dir = f"{ROOT}/verify"
            already_verified = os.path.isdir(verify_dir) and f"{arm}_ok.json" in os.listdir(verify_dir)
            if not already_verified:
                verify_local_adaptive(arm, loaded.model, loaded.tokenizer, policy, pool, use_ext, emb,
                                      gen_sha, loaded.batch, output_dir=verify_dir)
            meta = {
                "generator_checkpoint_sha256": gen_sha, "policy_checkpoint_path": cfg["policy_checkpoint"],
                "architecture": architecture, "rollout_mode": "local_adaptive", "H": H, "window": W,
                "feature_schema": {"num_scalar_features": 15, "embedding_enabled": False, "architecture": architecture},
                "base_seed": BASE_SEED,
            }
            _bulk_dispatch_local_adaptive(arm, pool, policy, use_ext, emb, gen_sha, special_ids, num_workers, meta)

        report = write_completion_report(ROOT, arm, expect_budget=(arm != "native"))
        print(f"[{arm}] COMPLETE: {json.dumps(report)}", flush=True)

    for pool in pools_by_arch.values():
        pool.shutdown()
    if native_pool is not None:
        native_pool.shutdown()


if __name__ == "__main__":
    main()
