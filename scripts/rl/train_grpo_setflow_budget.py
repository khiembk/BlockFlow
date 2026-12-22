"""P14 Stage 2: budget-conditioned binary-mask GRPO training over a frozen
P11 LM1B SetFlow generator (spec sections 5-6). Proposed new entry point --
not yet an existing command prior to this change.

A40-only, isolated from the H100 OWT training run: refuses to run on a
device that does not report as an NVIDIA A40 (no silent CPU/H100 fallback),
and never writes into the H100 training's output directories (every path
here is rooted at `cfg.output_dir`, a fresh `outputs/p14/<run_name>` tree).
"""
import copy
import logging
import os
import random

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from scripts.eval.generate_samples_setflow import resolve_special_ids
from scripts.utils import register_useful_resolvers, set_seed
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
from src.rl.setflow_rollout import run_budget_episode

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger(__name__)

register_useful_resolvers()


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
    policy_kwargs = dict(
        token_embed_dim=token_embed_dim,
        hidden_dim=cfg.policy.hidden_dim,
        num_layers=cfg.policy.num_layers,
        num_heads=cfg.policy.num_heads,
        dropout=cfg.policy.dropout,
        use_budget_prior=cfg.policy.use_budget_prior,
    )
    policy = BudgetMaskPolicy(**policy_kwargs)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.grpo.policy_lr)

    pool = None
    if use_pool:
        log.info("Starting %d rollout workers across %d GPU(s)", num_workers, num_gpus)
        pool = ParallelRolloutPool(
            num_gpus=num_gpus,
            num_workers=num_workers,
            checkpoint_path=cfg.generator.checkpoint_path,
            config_path=cfg.generator.config_path,
            expected_batch=cfg.generator.expected_batch,
            num_flow_steps=loaded.model.num_flow_steps,
            time_schedule=cfg.generator.time_schedule,
            policy_kwargs=policy_kwargs,
        )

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

    scorer_holder: dict = {}
    reward_fn = _build_reward_fn(cfg, scorer_holder, tokenizer)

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


if __name__ == "__main__":
    main()
