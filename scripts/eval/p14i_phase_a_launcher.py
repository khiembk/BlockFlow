"""P14i Phase A: N=1000 generation launcher for position-bias Arms A
(alpha=0, corrected calibration) and B (alpha=0.15, selected -- see
`outputs/p14i/phase_a/simulation/alpha_selection.json`). MLP architecture
only -- `p14i_posbias_equivalence_check.py` already proved MLP and
Transformer are byte-identical for both alphas, so dispatching Transformer
too would be pure duplication. Reuses P14h's shard/verify infrastructure
unchanged (`p14h_shards.py`, `p14h_verify_parallel.py`); `ParallelRolloutPool`
and `src/rl/parallel_rollout.py` are also unmodified -- only `policy_kwargs`
differs (`use_budget_prior=False`, `position_bias_enabled=True`,
`position_bias_init_alpha=<arm's alpha>`). No N=150 splice exists for these
brand-new arms; any partial shards already on disk are picked up for free by
`missing_ids`-driven resume. Exactly 2000 new samples total (1000/arm), zero
new generation beyond that.

P14i Phase C reuses this launcher unchanged for 2 stronger arms (alpha=0.30,
0.50) via the `--root`/`--arms` flags, writing to `outputs/p14i/phase_c`
instead of mutating `outputs/p14i/phase_a` -- `ROOT` is now a CLI-resolved
value (default unchanged) rather than a hardcoded module constant.
"""
import argparse
import json
import time

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.eval.generate_samples_setflow_budget import adaptive_trace_to_record
from scripts.eval.p14f_acceptance_probe_step400 import load_policy
from scripts.eval.p14h_shards import missing_ids, write_completion_report, write_shard
from scripts.eval.p14h_verify_parallel import verify_local_adaptive
from scripts.eval.token_diversity import token_diversity_diagnostics
from src.rl.parallel_rollout import ParallelRolloutPool
from src.rl.setflow_checkpoint import load_frozen_setflow_generator

ROOT = "outputs/p14i/phase_a"
CKPT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
H = 85
W = 16
BASE_SEED = 2815860
SHARD_SIZE = 25

ARMS = {
    "posbias_a_alpha0": {"policy_checkpoint": "outputs/p14i/mlp/policy_posbias_a_alpha0.pt", "alpha": 0.0},
    "posbias_b_alpha0.15": {"policy_checkpoint": "outputs/p14i/mlp/policy_posbias_b_alpha0.15.pt", "alpha": 0.15},
    # P14i Phase C additions -- stronger, untrained position-bias arms.
    "posbias_c_alpha0.3": {"policy_checkpoint": "outputs/p14i/mlp/policy_posbias_c_alpha0.3.pt", "alpha": 0.30},
    "posbias_d_alpha0.5": {"policy_checkpoint": "outputs/p14i/mlp/policy_posbias_d_alpha0.5.pt", "alpha": 0.50},
}


def _bulk_dispatch(root, arm, pool, policy, use_ext, emb, generator_sha256, special_ids, num_workers, meta):
    ids = missing_ids(root, arm)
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
        write_shard(root, arm, lo, hi, meta, shard_records)
        done += len(shard_records)
        elapsed = time.time() - t_start
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = len(ids)
        eta_sec = remaining / rate if rate > 0 else float("inf")
        print(f"[{arm}] wrote shard [{lo},{hi}] ({done} done this run, {remaining} remaining, "
              f"{rate:.3f} samples/sec, ETA {eta_sec/60:.1f} min)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-workers", type=int, default=8, help="total workers across 2 GPUs (P14h benchmark: 8 won)")
    parser.add_argument("--arms", nargs="+", default=list(ARMS.keys())[:2],
                         help="default: the original Phase A arms only (a_alpha0, b_alpha0.15)")
    parser.add_argument("--root", default=ROOT,
                         help="output root; Phase C passes outputs/p14i/phase_c so Phase A's own "
                              "outputs/p14i/phase_a tree is never touched")
    args = parser.parse_args()
    num_workers = args.num_workers
    root = args.root

    loaded = load_frozen_setflow_generator(checkpoint_path=CKPT, config_path=None, expected_batch=130000, device="cuda:0")
    loaded.model.eval()
    for p in loaded.model.parameters():
        p.requires_grad_(False)
    special_ids = resolve_special_ids(loaded.tokenizer)
    token_embed_dim = loaded.model.backbone.vocab_embed.embedding.shape[-1]
    gen_sha = loaded.checkpoint_sha256

    pool = None

    for arm in args.arms:
        cfg = ARMS[arm]
        policy, use_ext, emb = load_policy(cfg["policy_checkpoint"], token_embed_dim)
        assert policy.position_bias_enabled, f"{arm}: loaded policy does not have position_bias_enabled"

        if pool is None:
            policy_kwargs = dict(
                token_embed_dim=token_embed_dim, num_scalar_features=15, hidden_dim=218,
                use_budget_prior=False, residual_blocks=2, architecture="mlp",
                position_bias_enabled=True, position_bias_init_alpha=cfg["alpha"], position_bias_len=16,
            )
            pool = ParallelRolloutPool(
                num_gpus=2, checkpoint_path=CKPT, config_path=None, expected_batch=130000,
                num_flow_steps=16, time_schedule="uniform_physical", policy_kwargs=policy_kwargs,
                num_workers=num_workers, rollout_mode="local_adaptive", window=W,
                use_extended_scalars=use_ext, embedding_enabled=emb,
            )
        else:
            # Arm B's alpha differs from Arm A's -- bias_init (a registered
            # buffer, not a state_dict-saved learnable param... it IS saved,
            # since register_buffer tensors are included in state_dict) is
            # per-alpha, so each dispatched policy_state_dict carries its own
            # correct bias_init/position_bias; the pool's own policy_kwargs
            # alpha only matters for the pool's internal fresh-construction
            # default, which is immediately overwritten by load_state_dict
            # on every dispatched task (confirmed: _worker_loop calls
            # policy.load_state_dict(policy_state_dict) per task).
            pass

        verify_local_adaptive(
            arm, loaded.model, loaded.tokenizer, policy, pool, use_ext, emb,
            gen_sha, loaded.batch, output_dir=f"{root}/verify",
        )
        meta = {
            "generator_checkpoint_sha256": gen_sha, "policy_checkpoint_path": cfg["policy_checkpoint"],
            "architecture": "mlp", "rollout_mode": "local_adaptive", "H": H, "window": W,
            "feature_schema": {
                "num_scalar_features": 15, "embedding_enabled": False, "architecture": "mlp",
                "position_bias_enabled": True, "position_bias_init_alpha": cfg["alpha"],
            },
            "base_seed": BASE_SEED,
        }
        _bulk_dispatch(root, arm, pool, policy, use_ext, emb, gen_sha, special_ids, num_workers, meta)
        report = write_completion_report(root, arm)
        print(f"[{arm}] COMPLETE: {json.dumps(report)}", flush=True)

    if pool is not None:
        pool.shutdown()


if __name__ == "__main__":
    main()
