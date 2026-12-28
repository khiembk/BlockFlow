"""P14 Stage 2: budget-conditioned binary-mask GRPO training over a frozen
P11 LM1B SetFlow generator (spec sections 5-6). Proposed new entry point --
not yet an existing command prior to this change.

A40-only, isolated from the H100 OWT training run: refuses to run on a
device that does not report as an NVIDIA A40 (no silent CPU/H100 fallback),
and never writes into the H100 training's output directories (every path
here is rooted at `cfg.output_dir`, a fresh `outputs/p14/<run_name>` tree).
"""
import copy
import hashlib
import json
import logging
import os
import random
import time

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.eval.generate_samples_setflow_budget import adaptive_trace_to_record, run_local_adaptive_record
from scripts.eval.token_diversity import token_diversity_diagnostics
from scripts.utils import register_useful_resolvers, set_seed
from src.rl.adaptive_grpo import AdaptiveGroupSample, adaptive_grpo_two_pass_update, adaptive_grpo_update
from src.rl.budget_grpo import BudgetGroupSample, budget_grpo_update
from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.budget_rewards import (
    DEFAULT_H_FLOOR,
    DEFAULT_LAMBDA_ENTROPY,
    DEFAULT_LAMBDA_H,
    DEFAULT_LAMBDA_REP4,
    DEFAULT_MIN_VALID_LENGTH,
    Gpt2SmallScorer,
    compute_endpoint_confidence_debug_reward,
    compute_lm1b_quality_entropy_floor_reward,
    compute_lm1b_quality_entropy_proxy_reward,
    compute_lm1b_quality_proxy_reward,
    compute_original_task_reward,
    resolve_special_ids_including_unk,
)
from src.rl.parallel_rollout import ParallelRolloutPool
from src.rl.seeding import derive_group_seeds
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import (
    ADAPTIVE_CANVAS_LENGTH_DEFAULT,
    ADAPTIVE_H_NORM_DEFAULT,
    EARLY_CONFIDENCE_CALLS,
    NUM_SCALAR_FEATURES,
    NUM_SCALAR_FEATURES_EXTENDED,
    run_budget_episode,
    run_local_adaptive_episode,
)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger(__name__)

register_useful_resolvers()

ADAPTIVE_SCALAR_FEATURE_NAMES = (
    "top1_prob", "normalized_entropy", "top_two_margin", "bounded_log_confidence",
    "absolute_position_norm", "position_relative_to_frontier_norm",
    "global_unresolved_fraction", "window_fill_fraction", "rounds_remaining_fraction",
    "budget_fraction", "remaining_budget_fraction", "mandatory_window_fraction",
)
# P14f: the legacy 12 plus 3 early (intermediate-solver-call) top-1
# confidence features -- see `src.rl.setflow_rollout.EARLY_CONFIDENCE_CALLS`.
ADAPTIVE_SCALAR_FEATURE_NAMES_EXTENDED = ADAPTIVE_SCALAR_FEATURE_NAMES + tuple(
    f"early_confidence_call{c}" for c in EARLY_CONFIDENCE_CALLS
)
# Validation seeds are deliberately drawn from fixed, disjoint offset bands,
# entirely independent of `derive_group_seeds`'s training-seed stream -- see
# `_run_local_adaptive_training_loop`'s docstring for why.
VALIDATION_SMALL_BASE_SEED = {32: 900_000, 64: 950_000}  # 32 fixed seeds per H, every eval_every steps
VALIDATION_FULL_BASE_SEED = {32: 970_000, 64: 980_000}  # 150 fixed seeds per H, at 500/1000/1500
# Legacy bands above top out at 980_000+149=980_149. P14d: any H not in the
# legacy dicts (e.g. H=85, used only for frozen-generator eval sweeps, never
# for training) gets a SHA256-derived base seed in a disjoint band starting
# at 2_000_000, so it can never collide with an existing or future legacy
# entry while staying fully deterministic (same H + kind -> same seed, every
# run, every process).
_P14D_VALIDATION_SEED_BAND_START = 2_000_000
_P14D_VALIDATION_SEED_BAND_SIZE = 1_000_000


def _resolve_validation_base_seed(H: int, legacy: dict) -> int:
    """Returns `legacy[H]` unchanged for H in {32, 64} (the exact P14c seed
    ranges must never shift). For any other H, deterministically derives a
    disjoint base seed via SHA256 -- never a silent reuse of another H's
    seeds, never random across runs."""
    if H in legacy:
        return legacy[H]
    kind = "small" if legacy is VALIDATION_SMALL_BASE_SEED else "full"
    digest = hashlib.sha256(f"p14d_validation_seed::{kind}::H={H}".encode()).hexdigest()
    offset = int(digest[:8], 16) % _P14D_VALIDATION_SEED_BAND_SIZE
    return _P14D_VALIDATION_SEED_BAND_START + offset


MAX_CONSECUTIVE_SKIPS = 50


def _assert_allocated_a40(device: str) -> None:
    if device == "cpu":
        raise RuntimeError(
            "No CUDA device visible -- refusing to silently fall back to CPU "
            "for a P14 GPU training run."
        )
    name = torch.cuda.get_device_name(device)
    if "A40" not in name:
        raise RuntimeError(
            f"Selected device {device!r} reports as {name!r}, not an A40. "
            f"P14 Stage 2 must run on the allocated A40 server only -- "
            f"refusing to silently use a different GPU (e.g. the H100 "
            f"running the OWT training job)."
        )
    log.info("Confirmed A40 device: %s (%s)", device, name)


def _build_reward_fn(cfg: DictConfig, scorer_holder: dict, tokenizer):
    mode = cfg.reward.mode
    if float(cfg.reward.cost_penalty) != 0.0:
        raise ValueError(
            f"reward.cost_penalty={cfg.reward.cost_penalty} but P14 implements "
            f"no cost term anywhere -- set it to 0.0 explicitly."
        )
    if mode == "original_task":
        raise ValueError(
            "reward.mode='original_task' requires an author-supplied "
            "q_estimator callback wired in by the caller of this script "
            "(no CLI-level default is provided, since synthesizing one "
            "would misrepresent the theoretical reward). Use "
            "'lm1b_quality_entropy_floor', 'lm1b_quality_entropy_proxy', or "
            "'endpoint_confidence_debug' for a runnable, explicitly-labeled-"
            "as-proxy alternative."
        )
    elif mode == "lm1b_quality_proxy":
        log.warning(
            "reward.mode='lm1b_quality_proxy' has no diversity term and is "
            "known to be exploitable (observed: collapse to a repeated "
            "degenerate token). Prefer 'lm1b_quality_entropy_proxy' unless "
            "you have a specific reason not to."
        )
        def reward_fn(episode, decoded_text):
            if "scorer" not in scorer_holder:
                scorer_holder["scorer"] = Gpt2SmallScorer(device="cuda", model_name=cfg.reward.scorer_model)
            return compute_lm1b_quality_proxy_reward(decoded_text, scorer_holder["scorer"])
        return reward_fn
    elif mode == "lm1b_quality_entropy_proxy":
        special_ids = resolve_special_ids(tokenizer)
        lambda_entropy = float(cfg.reward.get("lambda_entropy", DEFAULT_LAMBDA_ENTROPY))
        def reward_fn(episode, decoded_text):
            if "scorer" not in scorer_holder:
                scorer_holder["scorer"] = Gpt2SmallScorer(device="cuda", model_name=cfg.reward.scorer_model)
            return compute_lm1b_quality_entropy_proxy_reward(
                episode, scorer_holder["scorer"], special_ids, lambda_entropy=lambda_entropy,
            )
        return reward_fn
    elif mode == "lm1b_quality_entropy_floor":
        special_ids = resolve_special_ids_including_unk(tokenizer)
        sep_id = getattr(tokenizer, "sep_token_id", None)
        lambda_h = float(cfg.reward.get("lambda_h", DEFAULT_LAMBDA_H))
        h_floor = float(cfg.reward.get("h_floor", DEFAULT_H_FLOOR))
        lambda_rep4 = float(cfg.reward.get("lambda_rep4", DEFAULT_LAMBDA_REP4))
        min_valid_length = int(cfg.reward.get("min_valid_length", DEFAULT_MIN_VALID_LENGTH))
        def reward_fn(episode, decoded_text):
            if "scorer" not in scorer_holder:
                scorer_holder["scorer"] = Gpt2SmallScorer(device="cuda", model_name=cfg.reward.scorer_model)
            return compute_lm1b_quality_entropy_floor_reward(
                episode, scorer_holder["scorer"], special_ids, sep_id=sep_id,
                lambda_h=lambda_h, h_floor=h_floor, lambda_rep4=lambda_rep4,
                min_valid_length=min_valid_length,
            )
        return reward_fn
    elif mode == "endpoint_confidence_debug":
        def reward_fn(episode, decoded_text):
            return compute_endpoint_confidence_debug_reward(episode)
        return reward_fn
    else:
        raise ValueError(f"Unknown reward.mode={mode!r}")


@hydra.main(version_base=None, config_path="../../configs/rl", config_name="grpo_lm1b_budget")
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    rollout_mode = cfg.policy.get("rollout_mode", "budget")
    log.info("Resolved config (rollout_mode=%s):\n%s", rollout_mode, OmegaConf.to_yaml(cfg))
    num_gpus = int(cfg.generator.num_gpus)
    num_workers = int(cfg.generator.num_workers) if cfg.generator.num_workers else num_gpus
    use_pool = num_gpus > 1 or num_workers > 1
    if not use_pool:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _assert_allocated_a40(device)
    else:
        # Pooled rollouts (>1 GPU and/or >1 worker): every actual generator
        # forward pass happens inside a worker process pinned to its own
        # device (see `src/rl/parallel_rollout.py`); the main process never
        # runs the generator itself, so `device` here is only used to
        # size/verify the setup, not to place any model.
        if not torch.cuda.is_available():
            raise RuntimeError("generator.num_gpus/num_workers > 1 requires CUDA to be available.")
        if num_gpus > torch.cuda.device_count():
            raise ValueError(f"generator.num_gpus={num_gpus} but only {torch.cuda.device_count()} GPU(s) visible.")
        if num_workers < num_gpus:
            raise ValueError(f"generator.num_workers={num_workers} must be >= generator.num_gpus={num_gpus}.")
        for gpu_index in range(num_gpus):
            _assert_allocated_a40(f"cuda:{gpu_index}")
        device = "cuda:0"
    # `output_dir: ${cwd:}/outputs/...` + `hydra: job: chdir: true` means
    # Hydra has ALREADY cd'd into the resolved `output_dir` by the time
    # `main()` runs (that resolution, against the ORIGINAL cwd, is what
    # determined the chdir target in the first place). `${cwd:}` is
    # `os.getcwd` (uncached) -- re-accessing `cfg.output_dir` from inside
    # `main()` re-resolves it against the NEW, already-chdir'd cwd and
    # silently nests a second `outputs/p14/<run_name>/` inside itself. Since
    # `os.getcwd()` already equals the correct resolved `output_dir` at this
    # point, use it directly instead of touching `cfg.output_dir` again.
    output_dir = os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    # For num_gpus>1, load once on CPU purely to read identity metadata
    # (SHA-256/batch/run_name) and `token_embed_dim` for sizing the policy --
    # the actual per-GPU generator copies used for rollouts are loaded
    # independently inside each worker process below. For num_gpus==1, this
    # IS the generator used for rollouts (unchanged from the validated
    # single-GPU path).
    metadata_device = device if not use_pool else "cpu"
    log.info("Loading frozen generator from %s (device=%s)", cfg.generator.checkpoint_path, metadata_device)
    loaded = load_frozen_setflow_generator(
        checkpoint_path=cfg.generator.checkpoint_path,
        config_path=cfg.generator.config_path,
        expected_batch=cfg.generator.expected_batch,
        device=metadata_device,
    )
    model = loaded.model
    tokenizer = loaded.tokenizer
    log.info(
        "Generator loaded: batch=%s run_name=%s sha256=%s config_source=%s",
        loaded.batch, loaded.run_name, loaded.checkpoint_sha256, loaded.config_source,
    )

    # The policy stays on CPU: rollout observations (`RoundRecord.scalars`/
    # `.token_embeds`) are deliberately detached to CPU by
    # `setflow_rollout._extract_observation` (compact storage, no generator
    # re-execution needed for GRPO replay), and the controller itself is a
    # tiny MLP for which CPU compute is not a bottleneck relative to the
    # frozen 147M-param GPU generator doing the actual NFE-heavy work.
    token_embed_dim = model.backbone.vocab_embed.embedding.shape[-1]
    # P14f: opt-in 15-scalar observation (12 legacy + 3 early-confidence
    # features) -- defaults to the legacy 12 for every P14/P14a/P14c config
    # that never sets `policy.use_extended_scalars`.
    use_extended_scalars = bool(cfg.policy.get("use_extended_scalars", False))
    embedding_enabled = bool(cfg.policy.get("embedding_enabled", True))
    # P14g: architecture option ("mlp" default, byte-identical to every
    # pre-P14g config; "transformer" opts into the new attention-based
    # controller) -- see src/rl/budget_mask_policy.py.
    architecture = cfg.policy.get("architecture", "mlp")
    policy_kwargs = dict(
        token_embed_dim=token_embed_dim,
        num_scalar_features=NUM_SCALAR_FEATURES_EXTENDED if use_extended_scalars else NUM_SCALAR_FEATURES,
        hidden_dim=cfg.policy.hidden_dim,
        num_layers=cfg.policy.num_layers,
        num_heads=cfg.policy.num_heads,
        dropout=cfg.policy.dropout,
        use_budget_prior=cfg.policy.use_budget_prior,
        residual_blocks=int(cfg.policy.get("residual_blocks", 0)),
        architecture=architecture,
        transformer_blocks=int(cfg.policy.get("transformer_blocks", 2)),
        transformer_heads=int(cfg.policy.get("transformer_heads", 4)),
        transformer_ffn_dim=int(cfg.policy.get("transformer_ffn_dim", 512)),
        # P14j: wires the P14i position-bias controller (previously only
        # constructed by the eval-only checkpoint builder/generation paths)
        # into actual GRPO training -- defaults preserve every pre-P14j
        # config's behavior exactly (position_bias_enabled=False, matching
        # BudgetMaskPolicy's own default).
        position_bias_enabled=bool(cfg.policy.get("position_bias_enabled", False)),
        position_bias_init_alpha=float(cfg.policy.get("position_bias_init_alpha", 0.0)),
        position_bias_len=int(cfg.policy.get("position_bias_len", 16)),
    )
    policy = BudgetMaskPolicy(**policy_kwargs)
    if policy.position_bias_enabled:
        log.info(
            "position_bias_enabled=True, init_alpha=%s, position_bias==bias_init at construction: %s",
            policy_kwargs["position_bias_init_alpha"], torch.equal(policy.position_bias, policy.bias_init),
        )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.policy_lr)
    num_trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    log.info("BudgetMaskPolicy trainable parameter count: %d", num_trainable)

    pool = None
    if use_pool:
        log.info("Starting %d rollout workers across %d GPU(s), rollout_mode=%s", num_workers, num_gpus, rollout_mode)
        pool = ParallelRolloutPool(
            num_gpus=num_gpus,
            num_workers=num_workers,
            checkpoint_path=cfg.generator.checkpoint_path,
            config_path=cfg.generator.config_path,
            expected_batch=cfg.generator.expected_batch,
            num_flow_steps=loaded.model.num_flow_steps,
            time_schedule=cfg.generator.time_schedule,
            policy_kwargs=policy_kwargs,
            rollout_mode=rollout_mode,
            window=cfg.policy.get("window") if rollout_mode == "local_adaptive" else None,
            use_extended_scalars=use_extended_scalars,
            embedding_enabled=embedding_enabled,
        )

    scorer_holder: dict = {}
    reward_fn = _build_reward_fn(cfg, scorer_holder, tokenizer)

    if rollout_mode == "local_adaptive":
        two_pass_ppo = bool(cfg.grpo.get("two_pass_ppo", False))
        try:
            if two_pass_ppo:
                _run_local_adaptive_two_pass_training_loop(cfg, policy, optimizer, pool, model, tokenizer, loaded, reward_fn, output_dir, device, num_trainable)
            else:
                _run_local_adaptive_training_loop(cfg, policy, optimizer, pool, model, tokenizer, loaded, reward_fn, output_dir, device, num_trainable)
        finally:
            if pool is not None:
                pool.shutdown()
        return

    global_step = 0
    if cfg.resume_from:
        log.info("Resuming policy/optimizer/RNG state from %s", cfg.resume_from)
        resume_payload = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        if resume_payload["generator_checkpoint_sha256"] != loaded.checkpoint_sha256:
            raise ValueError(
                f"resume_from={cfg.resume_from!r} was trained against generator "
                f"sha256={resume_payload['generator_checkpoint_sha256']!r}, but this "
                f"run loaded sha256={loaded.checkpoint_sha256!r} -- refusing to "
                f"resume a policy against a different generator identity."
            )
        policy.load_state_dict(resume_payload["policy_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        torch.set_rng_state(resume_payload["rng_state"])
        random.setstate(resume_payload["python_rng_state"])
        global_step = resume_payload["global_step"]
        log.info("Resumed at global_step=%d", global_step)

    train_rounds = [h for h in cfg.budget.train_rounds if h > 1]
    if not train_rounds:
        raise ValueError("budget.train_rounds has no H>1 entries -- H=1 carries no policy-learning signal.")

    try:
        _run_training_loop(cfg, policy, optimizer, pool, model, tokenizer, loaded, reward_fn, train_rounds, global_step, output_dir, device)
    finally:
        if pool is not None:
            pool.shutdown()


def _run_training_loop(cfg, policy, optimizer, pool, model, tokenizer, loaded, reward_fn, train_rounds, global_step, output_dir, device):
    for _ in range(cfg.grpo.num_updates):
        step = global_step + 1
        groups = []
        for group_index in range(cfg.grpo.groups_per_update):
            H = random.choice(train_rounds)
            B = loaded.model.num_flow_steps * H
            # Single source of truth for seed derivation (src.rl.seeding) --
            # both the serial and pooled branches below consume the exact
            # same precomputed (gen_seed, mask_seed) pairs, so there is no
            # risk of the two paths drifting out of sync with each other,
            # and distinct `group_index` values (relevant once
            # groups_per_update > 1) can never collide even if two groups
            # in the same update happen to sample the same H.
            seed_pairs = derive_group_seeds(cfg.seed, step, group_index, H, cfg.grpo.group_size)

            if pool is not None:
                policy_state_dict_cpu = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                episodes = pool.run_group(policy_state_dict_cpu, B, seed_pairs)
            else:
                episodes = []
                for gen_seed, mask_seed in seed_pairs:
                    def action_fn(scalars, token_embeds, b, h_eff, rng, _policy=policy):
                        return _policy.sample_action(scalars, token_embeds, b, h_eff, rng)

                    episode = run_budget_episode(
                        model, budget_B=B, action_fn=action_fn,
                        num_flow_steps=loaded.model.num_flow_steps,
                        time_schedule=cfg.generator.time_schedule,
                        device=device, generator_seed=gen_seed, mask_seed=mask_seed,
                        decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                    )
                    episodes.append(episode)

            group = []
            for episode in episodes:
                reward_result = reward_fn(episode, episode.decoded_text)
                group.append(BudgetGroupSample(episode=episode, reward=reward_result["reward"]))
            groups.append(group)

        stats = budget_grpo_update(
            policy, optimizer, groups,
            clip_eps=cfg.grpo.clip_eps, max_grad_norm=cfg.grpo.max_grad_norm, eps_a=cfg.grpo.eps_a,
            epochs=cfg.grpo.epochs,
        )
        global_step += 1

        if global_step % cfg.logging.log_every == 0:
            log.info("step=%d H=%s stats=%s", global_step, H, stats)

        if global_step % cfg.logging.save_every == 0:
            ckpt_path = os.path.join(output_dir, f"policy_step{global_step}.pt")
            torch.save(
                {
                    "policy_state_dict": policy.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "global_step": global_step,
                    "rng_state": torch.get_rng_state(),
                    "python_rng_state": random.getstate(),
                    "generator_checkpoint_path": loaded.checkpoint_path,
                    "generator_checkpoint_sha256": loaded.checkpoint_sha256,
                    "generator_batch": loaded.batch,
                    "generator_run_name": loaded.run_name,
                    "resolved_config": OmegaConf.to_container(cfg, resolve=True),
                },
                ckpt_path,
            )
            log.info("Saved policy checkpoint to %s", ckpt_path)


def _build_h_target_sequence(seed: int, h_values: list, per_h_count: int) -> list:
    """P14c: a fixed-length, SHUFFLED sequence of `H` assignments -- exactly
    `per_h_count` occurrences of each value in `h_values` -- consumed one
    element per SUCCESSFUL optimizer update (not per attempt). Shuffling is
    a pure function of `seed` alone, so a fresh (non-resumed) run always
    regenerates the identical sequence; resumed runs instead reload the
    exact persisted sequence from the checkpoint (belt-and-suspenders
    against any future change to Python's `random.shuffle` algorithm)."""
    sequence = []
    for h in h_values:
        sequence.extend([h] * per_h_count)
    random.Random(seed).shuffle(sequence)
    return sequence


def _extend_h_target_sequence(old_sequence: list, seed: int, h_values: list, new_total_count: int) -> list:
    """P14g: extends an already-resumed `target_sequence` to a LARGER total
    group count (e.g. continuing a completed 1000-optimizer-step run to
    2000), without ever retroactively changing which `H` was assigned to a
    group that has already run. The already-consumed prefix (`old_sequence`,
    verbatim) is kept byte-for-byte; only a freshly-shuffled SUFFIX is
    appended, sized so the full extended sequence still has exactly
    `new_total_count // len(h_values)` occurrences of every `H` value
    overall. Raises if `old_sequence` already exceeds that per-H budget for
    any value (would mean the requested `new_total_count` is smaller than
    what's already been run, or a train_rounds change — not a valid pure
    extension)."""
    if not old_sequence:
        raise ValueError("_extend_h_target_sequence requires a nonempty old_sequence")
    per_h_count, remainder = divmod(new_total_count, len(h_values))
    if remainder != 0:
        raise ValueError(
            f"new_total_count={new_total_count} does not split evenly across "
            f"{len(h_values)} H values in train_rounds={h_values}."
        )
    old_counts = {h: 0 for h in h_values}
    for h in old_sequence:
        if h not in old_counts:
            raise ValueError(f"old_sequence contains H={h}, not in current train_rounds={h_values}")
        old_counts[h] += 1
    suffix = []
    for h in h_values:
        need = per_h_count - old_counts[h]
        if need < 0:
            raise ValueError(
                f"old_sequence already has {old_counts[h]} occurrences of H={h}, "
                f"exceeding the new per-H budget of {per_h_count} -- "
                f"new_total_count={new_total_count} is not a valid extension."
            )
        suffix.extend([h] * need)
    # A seed distinct from `_build_h_target_sequence`'s own `random.Random(seed)`
    # call (which only ever shuffles a FRESH, non-resumed sequence) -- this
    # shuffles only the NEW suffix, so it must never collide with that stream.
    random.Random(repr((seed, "extend", new_total_count))).shuffle(suffix)
    return list(old_sequence) + suffix


def _dump_diagnostics(output_dir: str, tag: str, payload: dict) -> str:
    diag_dir = os.path.join(output_dir, "diagnostics")
    os.makedirs(diag_dir, exist_ok=True)
    path = os.path.join(diag_dir, f"{tag}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def _save_adaptive_checkpoint(output_dir, tag, policy, optimizer, target_sequence, seq_idx, attempt_counter, loaded, cfg):
    # P14f: `use_extended_scalars`/`embedding_enabled` are read from `cfg`
    # itself (the single source of truth for the whole run), defaulting to
    # the P14c legacy values (False/True) when absent so resuming or
    # re-saving an old P14c config is completely unaffected.
    use_extended_scalars = bool(cfg.policy.get("use_extended_scalars", False))
    embedding_enabled = bool(cfg.policy.get("embedding_enabled", True))
    ckpt_path = os.path.join(output_dir, f"policy_{tag}.pt")
    tmp_path = ckpt_path + ".tmp"
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": seq_idx,  # successful-update counter, for backward-compat with the old field name
            "seq_idx": seq_idx,
            "attempt_counter": attempt_counter,
            "target_sequence": target_sequence,
            "rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "generator_checkpoint_path": loaded.checkpoint_path,
            "generator_checkpoint_sha256": loaded.checkpoint_sha256,
            "generator_batch": loaded.batch,
            "generator_run_name": loaded.run_name,
            "feature_schema": {
                "num_scalar_features": NUM_SCALAR_FEATURES_EXTENDED if use_extended_scalars else NUM_SCALAR_FEATURES,
                "feature_names": ADAPTIVE_SCALAR_FEATURE_NAMES_EXTENDED if use_extended_scalars else ADAPTIVE_SCALAR_FEATURE_NAMES,
                "length_norm": ADAPTIVE_CANVAS_LENGTH_DEFAULT,
                "h_norm": ADAPTIVE_H_NORM_DEFAULT,
                "embedding_enabled": embedding_enabled,
            },
            "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)  # atomic on POSIX: readers never observe a partially-written checkpoint
    log.info("Saved policy checkpoint to %s", ckpt_path)
    return ckpt_path


def _update_diagnostics(H: int, episodes: list, reward_results: list, stats: dict, special_ids: set) -> dict:
    """Per-successful-update diagnostics for spec section 6.4's logging
    requirement (NLL, reward components, valid lengths, raw/filtered
    entropy, rep4, cross-sample duplicate rate, dominant output share,
    action-size/mandatory-vs-optional/fully-deterministic-round breakdown,
    actual-NFE distribution, early-finish rate, gradients, worker timings).
    Flushed (averaged over the last `log_every` successful updates, per H)
    by `_flush_h_log`."""
    texts = [ep.decoded_text or "" for ep in episodes]
    n = max(len(texts), 1)
    counts = {}
    for t in texts:
        counts[t] = counts.get(t, 0) + 1
    unique_fraction = len(counts) / n
    dominant_share = max(counts.values()) / n if counts else 0.0

    diag_list = [
        token_diversity_diagnostics(raw_full_ids=ep.raw_full_ids, seed_len=1, special_ids=special_ids)
        for ep in episodes
    ]
    entropy_raw = [d["views"]["raw_continuation_only"]["entropy_nats"] for d in diag_list]
    entropy_filtered = [d["views"]["continuation_no_special_ids"]["entropy_nats"] for d in diag_list]

    action_sizes = [len(r.committed_positions) for ep in episodes for r in ep.rounds]
    mandatory_sizes = [r.r for ep in episodes for r in ep.rounds]
    optional_sizes = [len(r.committed_positions) - r.r for ep in episodes for r in ep.rounds]
    num_deterministic_rounds = sum(1 for ep in episodes for r in ep.rounds if r.is_deterministic)
    total_rounds = sum(len(ep.rounds) for ep in episodes)
    early_finish = sum(1 for ep in episodes if ep.actual_rounds < ep.effective_H)
    nfes = [ep.actual_nfe for ep in episodes]
    elapsed = [ep.elapsed_sec for ep in episodes]

    return {
        "H": H,
        "mean_nll": sum(r["mean_nll"] for r in reward_results) / len(reward_results),
        "mean_h": sum(r["h"] for r in reward_results) / len(reward_results),
        "mean_rep4": sum(r["rep4"] for r in reward_results) / len(reward_results),
        "mean_valid_length": sum(r["valid_length"] for r in reward_results) / len(reward_results),
        "mean_entropy_raw": sum(entropy_raw) / len(entropy_raw),
        "mean_entropy_filtered": sum(entropy_filtered) / len(entropy_filtered),
        "duplicate_rate": 1.0 - unique_fraction,
        "dominant_output_share": dominant_share,
        "mean_action_size": sum(action_sizes) / max(len(action_sizes), 1),
        "mean_mandatory_size": sum(mandatory_sizes) / max(len(mandatory_sizes), 1),
        "mean_optional_size": sum(optional_sizes) / max(len(optional_sizes), 1),
        "fully_deterministic_round_fraction": num_deterministic_rounds / max(total_rounds, 1),
        "mean_nfe": sum(nfes) / len(nfes),
        "early_finish_rate": early_finish / len(episodes),
        "grad_norm": stats.get("grad_norm"),
        "loss": stats.get("loss"),
        "clip_fraction": stats.get("clip_fraction"),
        "mean_wall_sec_per_episode": sum(elapsed) / len(elapsed),
    }


def _flush_h_log(H: int, buf: list) -> None:
    if not buf:
        return
    keys = [k for k in buf[0].keys() if k != "H"]
    agg = {k: sum(d[k] for d in buf) / len(buf) for k in keys}
    log.info("H=%d (mean over last %d successful updates): %s", H, len(buf), json.dumps(agg))


def _run_validation_sweep(model, tokenizer, policy, H, W, seeds, special_ids, policy_version, output_dir, tag, pool=None, num_flow_steps=16, use_extended_scalars=False, embedding_enabled=True):
    """Runs one episode per seed in `seeds` under the CURRENT policy
    weights, in eval() mode, with the global torch/python RNG state saved
    and restored around the sweep so validation never perturbs (or is
    perturbed by) the training seed stream (spec: "Keep validation RNG
    isolated"). Writes the same `{"records": ..., "metadata": ...}` schema
    `generate_samples_setflow_budget.py`'s CLI produces, so the exact same
    downstream GenPPL/MAUVE scripts can consume these files unmodified.

    IMPORTANT: when `pool` is given (the `num_gpus>1` training configuration
    actually used for the real run), this dispatches through the pool's
    GPU-resident worker models in chunks, NOT through `model` directly --
    the main training process's own `model` is CPU-only metadata in that
    configuration (see `main()`), so calling the rollout against it would
    silently run a 147M-parameter generator on CPU, many times slower than
    the intended GPU path. `model`/`tokenizer` are still used for the
    serial (`pool is None`) fallback and for `tokenizer`-only needs.

    Returns `(metadata, collapse_flag)`."""
    was_training = policy.training
    policy.eval()
    torch_rng_state = torch.get_rng_state()
    py_rng_state = random.getstate()
    try:
        records = []
        if pool is not None:
            policy_state_dict_cpu = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
            chunk_size = 4
            for i in range(0, len(seeds), chunk_size):
                chunk = seeds[i : i + chunk_size]
                seed_pairs = [(s, s + 3_000_000) for s in chunk]
                traces = pool.run_group(policy_state_dict_cpu, H, seed_pairs, policy_version=policy_version)
                for s, trace in zip(chunk, traces):
                    record = adaptive_trace_to_record(trace, s, H, W, num_flow_steps)
                    record["diagnostics"] = token_diversity_diagnostics(
                        raw_full_ids=record["raw_full_ids"], seed_len=1, special_ids=special_ids,
                    )
                    records.append(record)
        else:
            for seed in seeds:
                record = run_local_adaptive_record(
                    model, tokenizer, seed, H=H, W=W, policy=policy, policy_version=policy_version,
                    use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                )
                record["diagnostics"] = token_diversity_diagnostics(
                    raw_full_ids=record["raw_full_ids"], seed_len=1, special_ids=special_ids,
                )
                records.append(record)
    finally:
        torch.set_rng_state(torch_rng_state)
        random.setstate(py_rng_state)
        if was_training:
            policy.train()

    num_empty = sum(1 for r in records if not r["decoded_text"].strip())
    unique_fraction = len(set(r["decoded_text"] for r in records)) / max(len(records), 1)
    metadata = {
        "H": H, "window": W, "num_samples": len(records), "num_empty_decoded": num_empty,
        "unique_decoded_fraction": unique_fraction,
        "mean_nfe": sum(r["nfe"] for r in records) / max(len(records), 1),
        "policy_version": policy_version, "tag": tag,
    }
    out_dir = os.path.join(output_dir, "eval")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{tag}_H{H}.json")
    with open(out_path, "w") as f:
        json.dump({"samples": [r["decoded_text"] for r in records], "records": records, "metadata": metadata}, f)
    log.info("Wrote validation sweep %s", out_path)

    collapse_flag = unique_fraction < 0.2 or num_empty > len(records) * 0.5
    if collapse_flag:
        log.warning(
            "Possible collapse at %s (H=%d): unique_decoded_fraction=%.3f, empty=%d/%d",
            tag, H, unique_fraction, num_empty, len(records),
        )
    return metadata, collapse_flag


def _run_local_adaptive_training_loop(cfg, policy, optimizer, pool, model, tokenizer, loaded, reward_fn, output_dir, device, num_trainable):
    """P14c training loop (spec sections 4-6). Trains ONE controller for
    `cfg.grpo.num_updates` SUCCESSFUL optimizer updates total, split exactly
    evenly between `cfg.budget.train_rounds`'s two H values via a pre-
    shuffled target sequence (`_build_h_target_sequence`); skipped updates
    (zero-advantage / no-stochastic-decision / non-finite) retry the SAME H
    with a fresh attempt (and therefore fresh seeds -- see
    `src.rl.seeding.derive_group_seeds`'s `global_update` argument, which
    this loop feeds an ever-increasing `attempt_counter`, NOT the successful-
    update index) without advancing the target sequence. `cfg.grpo.
    num_updates` is treated as an ABSOLUTE target across resume: a resumed
    run reloads `seq_idx`/`attempt_counter`/`target_sequence` from the
    checkpoint and continues exactly where it left off.
    """
    train_rounds = sorted(set(int(h) for h in cfg.budget.train_rounds))
    if len(train_rounds) < 1:
        raise ValueError("budget.train_rounds must list at least one H for local_adaptive training.")
    per_h_count = cfg.grpo.num_updates // len(train_rounds)
    if per_h_count * len(train_rounds) != cfg.grpo.num_updates:
        raise ValueError(
            f"grpo.num_updates={cfg.grpo.num_updates} does not split evenly across "
            f"{len(train_rounds)} H values in budget.train_rounds={train_rounds}."
        )
    W = int(cfg.policy.window)
    use_extended_scalars = bool(cfg.policy.get("use_extended_scalars", False))
    embedding_enabled = bool(cfg.policy.get("embedding_enabled", True))
    # P14f: an optional unified eval schedule (checkpoint + N=150 sweep at
    # EVERY listed step, e.g. [0,25,50,75,100,200,...,1000]), replacing the
    # P14c legacy quick(N=32)-every-eval_every + full(N=150)-at-(500,1000,1500)
    # split. Absent (the P14c default): behavior is completely unchanged.
    eval_steps = cfg.logging.get("eval_steps", None)
    eval_steps = sorted(set(int(s) for s in eval_steps)) if eval_steps else None
    eval_steps_n_samples = int(cfg.logging.get("eval_steps_n_samples", 150))

    special_ids = resolve_special_ids(tokenizer)

    seq_idx = 0
    attempt_counter = 0
    target_sequence = _build_h_target_sequence(cfg.seed, train_rounds, per_h_count)

    if cfg.resume_from:
        log.info("Resuming policy/optimizer/RNG/schedule state from %s", cfg.resume_from)
        resume_payload = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        if resume_payload["generator_checkpoint_sha256"] != loaded.checkpoint_sha256:
            raise ValueError(
                f"resume_from={cfg.resume_from!r} was trained against generator "
                f"sha256={resume_payload['generator_checkpoint_sha256']!r}, but this "
                f"run loaded sha256={loaded.checkpoint_sha256!r} -- refusing to "
                f"resume a policy against a different generator identity."
            )
        policy.load_state_dict(resume_payload["policy_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        torch.set_rng_state(resume_payload["rng_state"])
        random.setstate(resume_payload["python_rng_state"])
        seq_idx = resume_payload["seq_idx"]
        attempt_counter = resume_payload["attempt_counter"]
        target_sequence = resume_payload["target_sequence"]
        log.info("Resumed at seq_idx=%d (attempt_counter=%d) of %d target", seq_idx, attempt_counter, len(target_sequence))
        if len(target_sequence) != cfg.grpo.num_updates:
            raise ValueError(
                f"Resumed target_sequence has length {len(target_sequence)}, but "
                f"grpo.num_updates={cfg.grpo.num_updates} -- the 1500-update target "
                f"must stay fixed across a resumed run."
            )

    num_flow_steps = loaded.model.num_flow_steps
    if seq_idx == 0:
        _save_adaptive_checkpoint(output_dir, "step0", policy, optimizer, target_sequence, seq_idx, attempt_counter, loaded, cfg)
        if eval_steps is not None and 0 in eval_steps:
            for H in train_rounds:
                seeds = [_resolve_validation_base_seed(H, VALIDATION_FULL_BASE_SEED) + i for i in range(eval_steps_n_samples)]
                _run_validation_sweep(
                    model, tokenizer, policy, H, W, seeds, special_ids, policy_version=0, output_dir=output_dir,
                    tag="step0", pool=pool, num_flow_steps=num_flow_steps,
                    use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                )
        elif eval_steps is None:
            for H in train_rounds:
                seeds = [_resolve_validation_base_seed(H, VALIDATION_SMALL_BASE_SEED) + i for i in range(32)]
                _run_validation_sweep(
                    model, tokenizer, policy, H, W, seeds, special_ids, policy_version=0, output_dir=output_dir,
                    tag="quick_step0", pool=pool, num_flow_steps=num_flow_steps,
                    use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                )

    recent_metrics = {H: [] for H in train_rounds}
    consecutive_skips = 0

    while seq_idx < len(target_sequence):
        H = int(target_sequence[seq_idx])
        attempt_counter += 1
        policy_version = attempt_counter

        try:
            groups = []
            all_episodes = []
            all_reward_results = []
            for group_index in range(cfg.grpo.groups_per_update):
                seed_pairs = derive_group_seeds(cfg.seed, attempt_counter, group_index, H, cfg.grpo.group_size)

                if pool is not None:
                    policy_state_dict_cpu = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                    episodes = pool.run_group(policy_state_dict_cpu, H, seed_pairs, policy_version=policy_version)
                else:
                    episodes = []
                    for gen_seed, mask_seed in seed_pairs:
                        def action_fn(scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=None, _policy=policy):
                            return _policy.sample_adaptive_action(
                                scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=eligible_positions,
                            )

                        episode = run_local_adaptive_episode(
                            model, H=H, W=W, action_fn=action_fn,
                            num_flow_steps=loaded.model.num_flow_steps,
                            time_schedule=cfg.generator.time_schedule,
                            device=device, generator_seed=gen_seed, mask_seed=mask_seed,
                            decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                            policy_version=policy_version,
                            use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                        )
                        episodes.append(episode)

                group = []
                for episode in episodes:
                    reward_result = reward_fn(episode, episode.decoded_text)
                    group.append(AdaptiveGroupSample(episode=episode, reward=reward_result["reward"]))
                    all_episodes.append(episode)
                    all_reward_results.append(reward_result)
                groups.append(group)

            stats = adaptive_grpo_update(
                policy, optimizer, groups,
                clip_eps=cfg.grpo.clip_eps, max_grad_norm=cfg.grpo.max_grad_norm, eps_a=cfg.grpo.eps_a,
                epochs=cfg.grpo.epochs,
            )
        except Exception as exc:  # noqa: BLE001 -- save a diagnostic dump before this training run dies
            diag_path = _dump_diagnostics(
                output_dir, f"exception_attempt{attempt_counter}",
                {"attempt_counter": attempt_counter, "seq_idx": seq_idx, "H": H, "error": repr(exc)},
            )
            log.error("Exception during attempt=%d (seq_idx=%d, H=%d): %s. Diagnostics saved to %s", attempt_counter, seq_idx, H, exc, diag_path)
            raise

        if stats.get("skipped"):
            consecutive_skips += 1
            log.warning(
                "Update skipped (attempt=%d, seq_idx=%d, H=%d, reason=%s); retrying same H with fresh seeds (consecutive_skips=%d)",
                attempt_counter, seq_idx, H, stats.get("reason"), consecutive_skips,
            )
            if consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                diag_path = _dump_diagnostics(
                    output_dir, f"persistent_skip_attempt{attempt_counter}",
                    {
                        "attempt_counter": attempt_counter, "seq_idx": seq_idx, "H": H,
                        "consecutive_skips": consecutive_skips, "last_stats": stats,
                        "last_rewards": [r.reward for g in groups for r in g],
                        "last_decoded_texts": [ep.decoded_text for ep in all_episodes],
                    },
                )
                raise RuntimeError(
                    f"{consecutive_skips} consecutive skipped updates (H={H}) -- "
                    f"this indicates a persistent problem (e.g. reward/advantage "
                    f"degeneracy), not transient bad luck. Diagnostics saved to {diag_path}."
                )
            continue  # same seq_idx (same H), next attempt gets fresh seeds

        consecutive_skips = 0
        seq_idx += 1
        global_step = seq_idx

        diag = _update_diagnostics(H, all_episodes, all_reward_results, stats, special_ids)
        recent_metrics[H].append(diag)
        if len(recent_metrics[H]) >= cfg.logging.log_every:
            _flush_h_log(H, recent_metrics[H])
            recent_metrics[H] = []

        if global_step == 100:
            # Spec: "Check step 100 for collapse while continuing healthy
            # training" -- this is a diagnostic checkpoint, not a gate; a
            # collapse flag here is reported, not auto-aborted on.
            log.info("Step-100 diagnostic checkpoint reached (H=%d this update): %s", H, diag)

        if eval_steps is not None:
            # P14f unified schedule: checkpoint + one N=`eval_steps_n_samples`
            # sweep at EVERY listed step, nothing else (no separate
            # quick/full split, no independent save_every cadence).
            if global_step in eval_steps or global_step == len(target_sequence):
                _save_adaptive_checkpoint(output_dir, f"step{global_step}", policy, optimizer, target_sequence, seq_idx, attempt_counter, loaded, cfg)
            if global_step in eval_steps:
                for H_eval in train_rounds:
                    seeds = [_resolve_validation_base_seed(H_eval, VALIDATION_FULL_BASE_SEED) + i for i in range(eval_steps_n_samples)]
                    _run_validation_sweep(
                        model, tokenizer, policy, H_eval, W, seeds, special_ids,
                        policy_version=policy_version, output_dir=output_dir, tag=f"step{global_step}",
                        pool=pool, num_flow_steps=num_flow_steps,
                        use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                    )
        else:
            if global_step % cfg.logging.save_every == 0 or global_step == len(target_sequence):
                _save_adaptive_checkpoint(output_dir, f"step{global_step}", policy, optimizer, target_sequence, seq_idx, attempt_counter, loaded, cfg)

            if global_step % cfg.logging.eval_every == 0:
                for H_eval in train_rounds:
                    seeds = [_resolve_validation_base_seed(H_eval, VALIDATION_SMALL_BASE_SEED) + i for i in range(32)]
                    _run_validation_sweep(
                        model, tokenizer, policy, H_eval, W, seeds, special_ids,
                        policy_version=policy_version, output_dir=output_dir, tag=f"quick_step{global_step}",
                        pool=pool, num_flow_steps=num_flow_steps,
                        use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                    )

            if global_step in (500, 1000, 1500) and global_step <= len(target_sequence):
                for H_eval in train_rounds:
                    seeds = [_resolve_validation_base_seed(H_eval, VALIDATION_FULL_BASE_SEED) + i for i in range(150)]
                    _run_validation_sweep(
                        model, tokenizer, policy, H_eval, W, seeds, special_ids,
                        policy_version=policy_version, output_dir=output_dir, tag=f"full_step{global_step}",
                        pool=pool, num_flow_steps=num_flow_steps,
                        use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                    )

    for H in train_rounds:
        _flush_h_log(H, recent_metrics[H])
    log.info(
        "P14c training complete: %d successful updates (target %d), %d total attempts, trainable_params=%d",
        seq_idx, len(target_sequence), attempt_counter, num_trainable,
    )


def _commitment_size_histogram_by_thirds(episodes: list) -> dict:
    """P14g diagnostics (spec section 4): commitment sizes 1/2/3/4+, bucketed
    by which third of an episode's generation progress (round index) they
    occurred in, with discretionary-only (`not round.is_deterministic`)
    counts reported separately from all rounds."""
    def bucket(sz):
        return str(sz) if sz <= 3 else "4+"

    def _empty():
        return {0: {"1": 0, "2": 0, "3": 0, "4+": 0}, 1: {"1": 0, "2": 0, "3": 0, "4+": 0}, 2: {"1": 0, "2": 0, "3": 0, "4+": 0}}

    all_hist, disc_hist = _empty(), _empty()
    for ep in episodes:
        total_rounds = len(ep.rounds)
        for r in ep.rounds:
            third = min(2, int(3 * r.round_idx / max(total_rounds, 1)))
            sz_key = bucket(len(r.committed_positions))
            all_hist[third][sz_key] += 1
            if not r.is_deterministic:
                disc_hist[third][sz_key] += 1
    return {"all_positions_by_third": all_hist, "discretionary_only_by_third": disc_hist}


def _append_jsonl(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _save_adaptive_checkpoint_two_pass(output_dir, tag, policy, optimizer, target_sequence, group_count, optimizer_step_count, attempt_counter, loaded, cfg):
    """P14g: sibling of `_save_adaptive_checkpoint` for the two-pass loop --
    kept separate (not a modification of the P14c/P14f checkpoint writer)
    so the already-validated legacy checkpoint format/consumers are
    untouched. Stores `group_count` AND `optimizer_step_count` as distinct
    fields (spec: "both step counters restored" on resume) and records
    `architecture`/`transformer_*` in `feature_schema` so eval scripts never
    have to guess which controller body a checkpoint was trained with."""
    use_extended_scalars = bool(cfg.policy.get("use_extended_scalars", False))
    embedding_enabled = bool(cfg.policy.get("embedding_enabled", True))
    architecture = cfg.policy.get("architecture", "mlp")
    ckpt_path = os.path.join(output_dir, f"policy_step{optimizer_step_count}.pt")
    tmp_path = ckpt_path + ".tmp"
    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": optimizer_step_count,  # backward-compat field name -- now means OPTIMIZER steps
            "group_count": group_count,
            "optimizer_step_count": optimizer_step_count,
            "attempt_counter": attempt_counter,
            "target_sequence": target_sequence,
            "rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "generator_checkpoint_path": loaded.checkpoint_path,
            "generator_checkpoint_sha256": loaded.checkpoint_sha256,
            "generator_batch": loaded.batch,
            "generator_run_name": loaded.run_name,
            "feature_schema": {
                "num_scalar_features": NUM_SCALAR_FEATURES_EXTENDED if use_extended_scalars else NUM_SCALAR_FEATURES,
                "feature_names": ADAPTIVE_SCALAR_FEATURE_NAMES_EXTENDED if use_extended_scalars else ADAPTIVE_SCALAR_FEATURE_NAMES,
                "length_norm": ADAPTIVE_CANVAS_LENGTH_DEFAULT,
                "h_norm": ADAPTIVE_H_NORM_DEFAULT,
                "embedding_enabled": embedding_enabled,
                "architecture": architecture,
                "transformer_blocks": int(cfg.policy.get("transformer_blocks", 2)),
                "transformer_heads": int(cfg.policy.get("transformer_heads", 4)),
                "transformer_ffn_dim": int(cfg.policy.get("transformer_ffn_dim", 512)),
                "hidden_dim": int(cfg.policy.hidden_dim),
            },
            "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        },
        tmp_path,
    )
    os.replace(tmp_path, ckpt_path)
    log.info("Saved policy checkpoint to %s (group_count=%d, optimizer_step_count=%d)", ckpt_path, group_count, optimizer_step_count)
    return ckpt_path


def _ppo2_step_diagnostics(H, episodes, reward_results, epoch_stat, group_count, optimizer_step_count, attempt_counter, pass_idx, group_wall_sec, special_ids) -> dict:
    """P14g per-successful-optimizer-step diagnostics (spec section 4):
    policy movement (from `adaptive_grpo_two_pass_update`'s per-epoch
    stats), reward components with a reward-reconstruction check, commitment
    behavior (incl. the by-thirds size histogram), and cost. One row is
    written per successful `optimizer.step()` -- `pass_idx` (0 or 1 for
    `epochs=2`) distinguishes the two passes of the SAME group, which share
    the same rollout/reward/commitment data but have their OWN policy-
    movement stats."""
    texts = [ep.decoded_text or "" for ep in episodes]
    n = max(len(texts), 1)
    counts: dict = {}
    for t in texts:
        counts[t] = counts.get(t, 0) + 1
    unique_fraction = len(counts) / n
    dominant_share = max(counts.values()) / n if counts else 0.0

    diag_list = [
        token_diversity_diagnostics(raw_full_ids=ep.raw_full_ids, seed_len=1, special_ids=special_ids)
        for ep in episodes
    ]
    entropy_raw = [d["views"]["raw_continuation_only"]["entropy_nats"] for d in diag_list]
    entropy_filtered = [d["views"]["continuation_no_special_ids"]["entropy_nats"] for d in diag_list]

    action_sizes = [len(r.committed_positions) for ep in episodes for r in ep.rounds]
    mandatory_sizes = [r.r for ep in episodes for r in ep.rounds]
    optional_sizes = [len(r.committed_positions) - r.r for ep in episodes for r in ep.rounds]
    num_deterministic_rounds = sum(1 for ep in episodes for r in ep.rounds if r.is_deterministic)
    total_rounds = sum(len(ep.rounds) for ep in episodes)
    early_finish = sum(1 for ep in episodes if ep.actual_rounds < ep.effective_H)
    nfes = [ep.actual_nfe for ep in episodes]
    elapsed = [ep.elapsed_sec for ep in episodes]
    forced_token_fraction = sum(mandatory_sizes) / max(sum(action_sizes), 1)

    def _mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    def _std(xs):
        if len(xs) < 2:
            return 0.0
        m = _mean(xs)
        return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5

    rewards = [r["reward"] for r in reward_results]
    nlls = [r["mean_nll"] for r in reward_results]
    hs = [r["h"] for r in reward_results]
    rep4s = [r["rep4"] for r in reward_results]
    h_floor = reward_results[0].get("h_floor") if reward_results else None
    lambda_h = reward_results[0].get("lambda_h") if reward_results else None
    lambda_rep4 = reward_results[0].get("lambda_rep4") if reward_results else None
    below_floor_frac = (
        sum(1 for h in hs if h < h_floor) / max(len(hs), 1) if h_floor is not None else None
    )
    entropy_penalty = [lambda_h * max(0.0, h_floor - h) for h in hs] if (h_floor is not None and lambda_h is not None) else None
    rep4_penalty = [lambda_rep4 * r4 for r4 in rep4s] if lambda_rep4 is not None else None
    if entropy_penalty is not None and rep4_penalty is not None:
        reconstructed = [-nll - ep_pen - r4_pen for nll, ep_pen, r4_pen in zip(nlls, entropy_penalty, rep4_penalty)]
        max_reward_reconstruction_error = max((abs(a - b) for a, b in zip(rewards, reconstructed)), default=0.0)
    else:
        max_reward_reconstruction_error = None

    # NOTE: GPU memory is read from the MAIN training process only -- with
    # pooled rollout workers (num_workers>1), actual generator NFE compute
    # happens in separate worker subprocesses with their own CUDA contexts,
    # invisible to `torch.cuda.max_memory_allocated()` here. This number
    # reflects the main process's own footprint (chiefly the GPT2-Small
    # reward scorer), not the full job's GPU usage.
    gpu_mem_bytes = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None

    return {
        "group_count": group_count,
        "optimizer_step_count": optimizer_step_count,
        "attempt_counter": attempt_counter,
        "pass_idx": pass_idx,
        "H": H,
        "loss": epoch_stat.get("loss"),
        "grad_norm_pre_clip": epoch_stat.get("grad_norm"),
        "mean_ratio": epoch_stat.get("mean_ratio"),
        "min_ratio": epoch_stat.get("min_ratio"),
        "max_ratio": epoch_stat.get("max_ratio"),
        "out_of_range_fraction": epoch_stat.get("out_of_range_fraction"),
        "clip_active_fraction": epoch_stat.get("clip_active_fraction"),
        "max_abs_logp_delta_pre_step": epoch_stat.get("max_abs_logp_delta"),
        "p95_abs_log_ratio_pre_step": epoch_stat.get("p95_abs_log_ratio_pre_step"),
        "post_step_sampled_kl": epoch_stat.get("post_step_sampled_kl"),
        "post_step_p95_abs_log_ratio": epoch_stat.get("post_step_p95_abs_log_ratio"),
        "post_step_out_of_range_fraction": epoch_stat.get("post_step_out_of_range_fraction"),
        "num_stochastic_terms": epoch_stat.get("num_stochastic_terms"),
        "num_nonzero_advantage_trajectories": epoch_stat.get("num_nonzero_advantage_trajectories"),
        "mean_reward": _mean(rewards), "std_reward": _std(rewards),
        "mean_nll": _mean(nlls), "std_nll": _std(nlls),
        "mean_normalized_entropy_h": _mean(hs),
        "fraction_below_h_floor": below_floor_frac,
        "mean_entropy_penalty_weighted": _mean(entropy_penalty) if entropy_penalty is not None else None,
        "mean_rep4": _mean(rep4s),
        "mean_rep4_penalty_weighted": _mean(rep4_penalty) if rep4_penalty is not None else None,
        "max_reward_reconstruction_error": max_reward_reconstruction_error,
        "mean_entropy_raw": _mean(entropy_raw),
        "mean_entropy_filtered": _mean(entropy_filtered),
        "duplicate_rate": 1.0 - unique_fraction,
        "dominant_output_share": dominant_share,
        "mean_action_size": _mean(action_sizes),
        "mean_mandatory_size": _mean(mandatory_sizes),
        "mean_optional_size": _mean(optional_sizes),
        "fully_deterministic_round_fraction": num_deterministic_rounds / max(total_rounds, 1),
        "forced_token_fraction": forced_token_fraction,
        "mean_nfe": _mean(nfes),
        "early_finish_rate": early_finish / max(len(episodes), 1),
        "commitment_size_histogram_by_thirds": _commitment_size_histogram_by_thirds(episodes),
        "num_episodes_this_group": len(episodes),
        "group_wall_sec": group_wall_sec,
        "mean_wall_sec_per_episode": _mean(elapsed),
        "gpu_max_memory_allocated_bytes_main_process": gpu_mem_bytes,
    }


def _flush_ppo2_diagnostics(rows: list) -> None:
    if not rows:
        return
    numeric_keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and not isinstance(rows[0][k], bool)]
    agg = {}
    for k in numeric_keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            agg[k] = sum(vals) / len(vals)
    log.info(
        "P14g diagnostics summary over last %d optimizer step(s) (up to optimizer_step_count=%d, group_count=%d): %s",
        len(rows), rows[-1]["optimizer_step_count"], rows[-1]["group_count"], json.dumps(agg),
    )


def _run_local_adaptive_two_pass_training_loop(cfg, policy, optimizer, pool, model, tokenizer, loaded, reward_fn, output_dir, device, num_trainable):
    """P14g training loop (spec section 3): atomic two-pass (or N-pass)
    clipped-PPO GRPO over one frozen-behavior-policy group per iteration, via
    `adaptive_grpo_two_pass_update`. `cfg.grpo.num_updates` means the TOTAL
    number of successful `optimizer.step()` calls (e.g. 1000), NOT the
    number of groups -- `num_groups_target = num_updates // epochs` (500 for
    epochs=2) is the actual outer-loop bound, so this never runs
    `num_updates` groups with two passes each (which would silently double
    the intended step budget). `group_count` and `optimizer_step_count` are
    tracked and checkpointed separately; every checkpoint tag, eval trigger,
    and the final log line are keyed off `optimizer_step_count` alone.
    """
    train_rounds = sorted(set(int(h) for h in cfg.budget.train_rounds))
    if len(train_rounds) < 1:
        raise ValueError("budget.train_rounds must list at least one H for local_adaptive training.")
    epochs = int(cfg.grpo.epochs)
    if epochs < 1:
        raise ValueError(f"grpo.epochs={epochs} must be >= 1 for the two-pass path.")
    num_updates = int(cfg.grpo.num_updates)  # TOTAL OPTIMIZER STEPS target (P14g semantics)
    if num_updates % epochs != 0:
        raise ValueError(
            f"grpo.num_updates={num_updates} (total optimizer steps) must be evenly "
            f"divisible by grpo.epochs={epochs} (passes per group)."
        )
    num_groups_target = num_updates // epochs
    per_h_count = num_groups_target // len(train_rounds)
    if per_h_count * len(train_rounds) != num_groups_target:
        raise ValueError(
            f"num_groups_target={num_groups_target} does not split evenly across "
            f"{len(train_rounds)} H values in budget.train_rounds={train_rounds}."
        )
    W = int(cfg.policy.window)
    use_extended_scalars = bool(cfg.policy.get("use_extended_scalars", False))
    embedding_enabled = bool(cfg.policy.get("embedding_enabled", True))
    eval_steps = cfg.logging.get("eval_steps", None)
    eval_steps = sorted(set(int(s) for s in eval_steps)) if eval_steps else None
    eval_steps_n_samples = int(cfg.logging.get("eval_steps_n_samples", 150))
    diagnostics_every = int(cfg.logging.get("diagnostics_every", 10))

    special_ids = resolve_special_ids(tokenizer)

    group_count = 0
    optimizer_step_count = 0
    attempt_counter = 0
    target_sequence = _build_h_target_sequence(cfg.seed, train_rounds, per_h_count)

    if cfg.resume_from:
        log.info("Resuming policy/optimizer/RNG/schedule state from %s", cfg.resume_from)
        resume_payload = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
        if resume_payload["generator_checkpoint_sha256"] != loaded.checkpoint_sha256:
            raise ValueError(
                f"resume_from={cfg.resume_from!r} was trained against generator "
                f"sha256={resume_payload['generator_checkpoint_sha256']!r}, but this "
                f"run loaded sha256={loaded.checkpoint_sha256!r} -- refusing to "
                f"resume a policy against a different generator identity."
            )
        policy.load_state_dict(resume_payload["policy_state_dict"])
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        torch.set_rng_state(resume_payload["rng_state"])
        random.setstate(resume_payload["python_rng_state"])
        group_count = resume_payload["group_count"]
        optimizer_step_count = resume_payload["optimizer_step_count"]
        attempt_counter = resume_payload["attempt_counter"]
        target_sequence = resume_payload["target_sequence"]
        if len(target_sequence) < num_groups_target:
            # Deliberately EXTENDING a completed (or in-progress) run past its
            # original target (e.g. continuing 1000 optimizer steps to 2000).
            # The already-consumed prefix is preserved byte-for-byte -- only a
            # freshly-shuffled suffix is appended -- so no group that already
            # ran is retroactively reassigned a different H.
            log.info(
                "Extending resumed target_sequence from %d to %d groups (group_count=%d "
                "already consumed) -- training beyond the original target.",
                len(target_sequence), num_groups_target, group_count,
            )
            target_sequence = _extend_h_target_sequence(target_sequence, cfg.seed, train_rounds, num_groups_target)
        elif len(target_sequence) > num_groups_target:
            raise ValueError(
                f"Resumed target_sequence has length {len(target_sequence)}, but "
                f"num_groups_target={num_groups_target} is SMALLER -- refusing to "
                f"silently truncate a longer target down to a shorter one."
            )
        log.info(
            "Resumed at group_count=%d optimizer_step_count=%d (attempt_counter=%d) of %d groups target",
            group_count, optimizer_step_count, attempt_counter, len(target_sequence),
        )

    num_flow_steps = loaded.model.num_flow_steps
    jsonl_path = os.path.join(output_dir, "diagnostics", "steps.jsonl")

    if group_count == 0 and optimizer_step_count == 0:
        _save_adaptive_checkpoint_two_pass(output_dir, "step0", policy, optimizer, target_sequence, group_count, 0, attempt_counter, loaded, cfg)
        if eval_steps is not None and 0 in eval_steps:
            for H in train_rounds:
                seeds = [_resolve_validation_base_seed(H, VALIDATION_FULL_BASE_SEED) + i for i in range(eval_steps_n_samples)]
                _run_validation_sweep(
                    model, tokenizer, policy, H, W, seeds, special_ids, policy_version=0, output_dir=output_dir,
                    tag="step0", pool=pool, num_flow_steps=num_flow_steps,
                    use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                )

    recent_rows: list = []
    consecutive_skips = 0

    while group_count < num_groups_target:
        H = int(target_sequence[group_count])
        attempt_counter += 1
        policy_version = attempt_counter

        t_group_start = time.time()
        try:
            groups = []
            all_episodes = []
            all_reward_results = []
            for group_index in range(cfg.grpo.groups_per_update):
                seed_pairs = derive_group_seeds(cfg.seed, attempt_counter, group_index, H, cfg.grpo.group_size)

                if pool is not None:
                    policy_state_dict_cpu = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                    episodes = pool.run_group(policy_state_dict_cpu, H, seed_pairs, policy_version=policy_version)
                else:
                    episodes = []
                    for gen_seed, mask_seed in seed_pairs:
                        def action_fn(scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=None, _policy=policy):
                            return _policy.sample_adaptive_action(
                                scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=eligible_positions,
                            )

                        episode = run_local_adaptive_episode(
                            model, H=H, W=W, action_fn=action_fn,
                            num_flow_steps=loaded.model.num_flow_steps,
                            time_schedule=cfg.generator.time_schedule,
                            device=device, generator_seed=gen_seed, mask_seed=mask_seed,
                            decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                            policy_version=policy_version,
                            use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                        )
                        episodes.append(episode)

                group = []
                for episode in episodes:
                    reward_result = reward_fn(episode, episode.decoded_text)
                    group.append(AdaptiveGroupSample(episode=episode, reward=reward_result["reward"]))
                    all_episodes.append(episode)
                    all_reward_results.append(reward_result)
                groups.append(group)

            stats = adaptive_grpo_two_pass_update(
                policy, optimizer, groups,
                clip_eps=cfg.grpo.clip_eps, max_grad_norm=cfg.grpo.max_grad_norm, eps_a=cfg.grpo.eps_a,
                epochs=epochs,
            )
        except Exception as exc:  # noqa: BLE001 -- save a diagnostic dump before this training run dies
            diag_path = _dump_diagnostics(
                output_dir, f"exception_attempt{attempt_counter}",
                {"attempt_counter": attempt_counter, "group_count": group_count, "H": H, "error": repr(exc)},
            )
            log.error("Exception during attempt=%d (group_count=%d, H=%d): %s. Diagnostics saved to %s", attempt_counter, group_count, H, exc, diag_path)
            raise

        group_wall_sec = time.time() - t_group_start

        if stats.get("skipped"):
            consecutive_skips += 1
            log.warning(
                "Group skipped (attempt=%d, group_count=%d, H=%d, reason=%s); policy/optimizer rolled back "
                "to pre-group state by adaptive_grpo_two_pass_update, retrying same group with fresh seeds "
                "(consecutive_skips=%d)",
                attempt_counter, group_count, H, stats.get("reason"), consecutive_skips,
            )
            if consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                diag_path = _dump_diagnostics(
                    output_dir, f"persistent_skip_attempt{attempt_counter}",
                    {
                        "attempt_counter": attempt_counter, "group_count": group_count, "H": H,
                        "consecutive_skips": consecutive_skips, "last_stats": stats,
                        "last_rewards": [r.reward for g in groups for r in g],
                        "last_decoded_texts": [ep.decoded_text for ep in all_episodes],
                    },
                )
                raise RuntimeError(
                    f"{consecutive_skips} consecutive skipped groups (H={H}) -- this indicates a "
                    f"persistent problem, not transient bad luck. Diagnostics saved to {diag_path}."
                )
            continue  # same group_count (same H), next attempt gets fresh seeds; neither counter advances

        consecutive_skips = 0
        group_count += 1

        for epoch_stat in stats["epochs"]:
            optimizer_step_count += 1
            row = _ppo2_step_diagnostics(
                H, all_episodes, all_reward_results, epoch_stat, group_count, optimizer_step_count,
                attempt_counter, epoch_stat["epoch"], group_wall_sec, special_ids,
            )
            _append_jsonl(jsonl_path, row)
            recent_rows.append(row)
            if len(recent_rows) >= diagnostics_every:
                _flush_ppo2_diagnostics(recent_rows)
                recent_rows = []

            if eval_steps is not None:
                if optimizer_step_count in eval_steps or optimizer_step_count == num_updates:
                    _save_adaptive_checkpoint_two_pass(
                        output_dir, f"step{optimizer_step_count}", policy, optimizer, target_sequence,
                        group_count, optimizer_step_count, attempt_counter, loaded, cfg,
                    )
                if optimizer_step_count in eval_steps:
                    for H_eval in train_rounds:
                        seeds = [_resolve_validation_base_seed(H_eval, VALIDATION_FULL_BASE_SEED) + i for i in range(eval_steps_n_samples)]
                        _run_validation_sweep(
                            model, tokenizer, policy, H_eval, W, seeds, special_ids,
                            policy_version=policy_version, output_dir=output_dir, tag=f"step{optimizer_step_count}",
                            pool=pool, num_flow_steps=num_flow_steps,
                            use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                        )

    if recent_rows:
        _flush_ppo2_diagnostics(recent_rows)
    log.info(
        "P14g two-pass training complete: %d successful groups (target %d), %d optimizer steps (target %d), "
        "%d total attempts, trainable_params=%d",
        group_count, num_groups_target, optimizer_step_count, num_updates, attempt_counter, num_trainable,
    )


if __name__ == "__main__":
    main()
