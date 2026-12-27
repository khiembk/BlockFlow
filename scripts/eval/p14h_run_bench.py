"""P14h Phase 1: run the 1/2/4-workers-per-GPU benchmark on the
`mlp_step600` arm (real IDs 150-157), write the decision report, and print
the chosen config. Run once; the launcher reuses the chosen `num_workers`
across all arms."""
import json

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.eval.generate_samples_setflow_budget import adaptive_trace_to_record
from scripts.eval.p14f_acceptance_probe_step400 import load_policy
from scripts.eval.p14h_bench_workers import CONFIGS, pick_best_config, run_one_config, write_report
from scripts.eval.token_diversity import token_diversity_diagnostics
from src.rl.parallel_rollout import ParallelRolloutPool
from src.rl.setflow_checkpoint import load_frozen_setflow_generator

CKPT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
H = 85
OUTPUT_PATH = "outputs/p14h/phase1/bench/worker_count_benchmark.json"


def main():
    loaded = load_frozen_setflow_generator(checkpoint_path=CKPT, config_path=None, expected_batch=130000, device="cpu")
    special_ids = resolve_special_ids(loaded.tokenizer)
    token_embed_dim = loaded.model.backbone.vocab_embed.embedding.shape[-1]
    policy, use_ext, emb = load_policy("outputs/p14g/mlp/policy_step600.pt", token_embed_dim)
    policy_state_dict = {k: v.cpu() for k, v in policy.state_dict().items()}

    def pool_factory(num_workers):
        return ParallelRolloutPool(
            num_gpus=2, checkpoint_path=CKPT, config_path=None, expected_batch=130000,
            num_flow_steps=16, time_schedule="uniform_physical",
            policy_kwargs=dict(
                token_embed_dim=token_embed_dim, num_scalar_features=15, hidden_dim=218,
                use_budget_prior=True, residual_blocks=2, architecture="mlp",
            ),
            num_workers=num_workers, rollout_mode="local_adaptive", window=16,
            use_extended_scalars=use_ext, embedding_enabled=emb,
        )

    def dispatch_fn(pool, seeds):
        seed_pairs = [(s, s + 3_000_000) for s in seeds]
        traces = pool.run_group(policy_state_dict, H, seed_pairs, policy_version=0)
        out = {}
        for seed, trace in zip(seeds, traces):
            rec = adaptive_trace_to_record(trace, seed, H, 16, 16)
            rec["diagnostics"] = token_diversity_diagnostics(
                raw_full_ids=rec["raw_full_ids"], seed_len=1, special_ids=special_ids,
            )
            out[seed] = rec
        return out

    config_results = []
    for num_workers in CONFIGS:
        print(f"=== benchmarking num_workers={num_workers} ({num_workers // 2}/GPU) ===")
        result = run_one_config(num_workers, pool_factory, dispatch_fn)
        print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
        config_results.append(result)

    chosen = pick_best_config(config_results)
    payload = write_report(OUTPUT_PATH, config_results, chosen)
    print("CHOSEN:", json.dumps(payload["chosen"], indent=2))

    # Fold the chosen config's 8 real records (IDs 150-157) into mlp_step600's shard output.
    from scripts.eval.p14h_shards import write_shard
    chosen_cfg = next(c for c in config_results if c["num_workers"] == chosen["num_workers"])
    shard_records = []
    for sid in range(150, 158):
        rec = dict(chosen_cfg["records"][sid])
        rec["sample_id"] = sid
        rec["source"] = "fresh"
        shard_records.append(rec)
    meta = {
        "generator_checkpoint_sha256": loaded.checkpoint_sha256,
        "policy_checkpoint_path": "outputs/p14g/mlp/policy_step600.pt",
        "architecture": "mlp", "rollout_mode": "local_adaptive",
        "H": H, "window": 16, "feature_schema": {"num_scalar_features": 15, "embedding_enabled": False, "architecture": "mlp"},
        "base_seed": 2815860,
    }
    write_shard("outputs/p14h/phase1", "mlp_step600", 150, 157, meta, shard_records)
    print("Folded benchmark's 8 real records (IDs 150-157) into mlp_step600 shard output.")


if __name__ == "__main__":
    main()
