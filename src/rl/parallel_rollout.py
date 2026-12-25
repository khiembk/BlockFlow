"""Multi-GPU rollout parallelism for P14 Stage 2 (post-smoke speed
optimization, not part of the original mandatory spec).

Does NOT batch trajectories together (the frozen generator's
`SetFlow.generate()`/`_solve_candidates` are hard-asserted/written for
`batch_size=1`, and the G group members generally have DIFFERENT active-set
sizes at the same round index since each makes its own independent
stochastic mask decision -- true batching would require new padding/masking
machinery and risks subtly changing generation behavior). Instead, this runs
multiple INDEPENDENT `batch_size=1` rollouts concurrently across GPUs, each
through one of the unmodified `run_budget_episode` (P14/P14a) or
`run_local_adaptive_episode` (P14c) code paths already validated elsewhere.

One persistent worker process per GPU, each loading its own copy of the
frozen generator exactly once at startup (via the same
`load_frozen_setflow_generator` used everywhere else in P14). Workers pull
rollout tasks from a shared queue (natural load balancing -- whichever
worker finishes first picks up the next task) and return completed episode
traces, which are already CPU-resident (the rollout modules' observation
extractors detach everything to CPU by design), so they pickle across the
process boundary cleanly. The policy itself is never constructed as a
shared/duplicated training object across workers -- each worker only loads
the CURRENT policy weights (a small state_dict, sent per task) for
inference-only `sample_action`/`sample_adaptive_action` calls; the GRPO
update always happens once, in the main process, on the one true
policy/optimizer.
"""
import multiprocessing as mp

import torch

from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_checkpoint import load_frozen_setflow_generator
from src.rl.setflow_rollout import run_budget_episode, run_local_adaptive_episode

ROLLOUT_MODES = ("budget", "local_adaptive")


def _worker_loop(
    gpu_index, checkpoint_path, config_path, expected_batch,
    num_flow_steps, time_schedule, policy_kwargs, task_queue, result_queue,
    rollout_mode="budget", window=None, use_extended_scalars=False, embedding_enabled=True,
):
    torch.cuda.set_device(gpu_index)
    device = f"cuda:{gpu_index}"
    name = torch.cuda.get_device_name(device)
    if "A40" not in name:
        result_queue.put(("__worker_error__", f"device cuda:{gpu_index} reports as {name!r}, not an A40"))
        return

    loaded = load_frozen_setflow_generator(
        checkpoint_path, config_path=config_path, expected_batch=expected_batch, device=device,
    )
    model, tokenizer = loaded.model, loaded.tokenizer
    policy = BudgetMaskPolicy(**policy_kwargs)
    policy.eval()

    while True:
        task = task_queue.get()
        if task is None:
            break
        task_id, policy_state_dict, budget_or_H, gen_seed, mask_seed, policy_version = task
        try:
            policy.load_state_dict(policy_state_dict)

            if rollout_mode == "local_adaptive":
                def action_fn(scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=None, _policy=policy):
                    return _policy.sample_adaptive_action(
                        scalars, token_embeds, b, h_eff, A, r, n, rng, eligible_positions=eligible_positions,
                    )

                episode = run_local_adaptive_episode(
                    model, H=budget_or_H, W=window, action_fn=action_fn,
                    num_flow_steps=num_flow_steps, time_schedule=time_schedule,
                    device=device, generator_seed=gen_seed, mask_seed=mask_seed,
                    decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                    policy_version=policy_version,
                    use_extended_scalars=use_extended_scalars, embedding_enabled=embedding_enabled,
                )
            else:
                def action_fn(scalars, token_embeds, b, h_eff, rng, _policy=policy):
                    return _policy.sample_action(scalars, token_embeds, b, h_eff, rng)

                episode = run_budget_episode(
                    model, budget_B=budget_or_H, action_fn=action_fn,
                    num_flow_steps=num_flow_steps, time_schedule=time_schedule,
                    device=device, generator_seed=gen_seed, mask_seed=mask_seed,
                    decode_fn=lambda ids: tokenizer.decode(ids, skip_special_tokens=True),
                )
            result_queue.put((task_id, episode))
        except Exception as e:  # noqa: BLE001 -- surface worker exceptions to the main process rather than hanging it
            result_queue.put((task_id, e))


class ParallelRolloutPool:
    def __init__(
        self, num_gpus, checkpoint_path, config_path, expected_batch,
        num_flow_steps, time_schedule, policy_kwargs, num_workers=None,
        rollout_mode="budget", window=None, use_extended_scalars=False, embedding_enabled=True,
    ):
        """`num_workers` (default `num_gpus`) can exceed `num_gpus`: workers
        are assigned round-robin to GPUs (`worker_idx % num_gpus`), so
        multiple independent `batch_size=1` rollout processes can share one
        device. Each `_solve_candidates` call only occupies the GPU briefly
        (small tensors, short kernel launches) -- a single worker per device
        often leaves real compute headroom unused (observed ~50-57%
        utilization with one worker/GPU), so 2+ workers per GPU can improve
        throughput without touching the generator's own code path at all.
        Useful parallelism is still capped by how many rollout tasks are
        in flight at once (`group_size`, typically 4) -- more workers than
        that sit idle within a single training step.

        `rollout_mode`: `"budget"` (P14/P14a default, unchanged) or
        `"local_adaptive"` (P14c) -- fixed for the lifetime of one pool
        instance, since all workers in a pool serve the same experiment.
        `window` (W) is required iff `rollout_mode == "local_adaptive"`.

        `use_extended_scalars`/`embedding_enabled` (P14f, defaults `False`/
        `True` -- legacy behavior unchanged): forwarded verbatim to every
        worker's `run_local_adaptive_episode` call, fixed for the pool's
        lifetime like `rollout_mode`/`window` (one pool always serves one
        training run with one fixed feature schema and embedding setting).
        """
        if rollout_mode not in ROLLOUT_MODES:
            raise ValueError(f"rollout_mode={rollout_mode!r} must be one of {ROLLOUT_MODES}")
        if rollout_mode == "local_adaptive" and window is None:
            raise ValueError("rollout_mode='local_adaptive' requires window (W)")
        if num_gpus > torch.cuda.device_count():
            raise ValueError(
                f"Requested num_gpus={num_gpus} but only "
                f"{torch.cuda.device_count()} CUDA device(s) are visible."
            )
        self.rollout_mode = rollout_mode
        self.window = window
        num_workers = num_workers or num_gpus
        ctx = mp.get_context("spawn")
        self.task_queue = ctx.Queue()
        self.result_queue = ctx.Queue()
        self.workers = []
        for worker_idx in range(num_workers):
            gpu_index = worker_idx % num_gpus
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    gpu_index, checkpoint_path, config_path, expected_batch,
                    num_flow_steps, time_schedule, policy_kwargs,
                    self.task_queue, self.result_queue, rollout_mode, window,
                    use_extended_scalars, embedding_enabled,
                ),
                daemon=True,
            )
            p.start()
            self.workers.append(p)

    def run_group(self, policy_state_dict, budget_or_H, seed_pairs, policy_version=0):
        """`seed_pairs`: `[(gen_seed, mask_seed), ...]`, one pair per group
        member -- callers (both the serial and pooled branches in
        `train_grpo_setflow_budget.py`) must derive these via the shared
        `src.rl.seeding.derive_group_seeds` so both execution paths use the
        IDENTICAL seed mapping.

        `policy_version`: an integer the caller increments every time the
        dispatched `policy_state_dict` has actually changed (e.g. the
        training script's successful-update counter). Every returned
        episode is checked against the dispatched `policy_version` before
        being accepted -- a mismatch means a worker returned a STALE
        rollout (e.g. from an overlapping dispatch against old weights, or
        a worker that silently reused a cached episode), which must never
        be silently fed into a GRPO update under the assumption it reflects
        the current policy.
        """
        group_size = len(seed_pairs)
        for g, (gen_seed, mask_seed) in enumerate(seed_pairs):
            self.task_queue.put((g, policy_state_dict, budget_or_H, gen_seed, mask_seed, policy_version))

        results = {}
        for _ in range(group_size):
            task_id, payload = self.result_queue.get()
            if task_id == "__worker_error__":
                self.shutdown()
                raise RuntimeError(f"Rollout worker failed to start: {payload}")
            if isinstance(payload, Exception):
                self.shutdown()
                raise RuntimeError(f"Rollout worker raised during task {task_id}: {payload}") from payload
            if self.rollout_mode == "local_adaptive" and payload.policy_version != policy_version:
                self.shutdown()
                raise RuntimeError(
                    f"Stale rollout detected: dispatched policy_version={policy_version} "
                    f"but task {task_id} returned policy_version={payload.policy_version}."
                )
            results[task_id] = payload
        return [results[g] for g in range(group_size)]

    def shutdown(self):
        for _ in self.workers:
            self.task_queue.put(None)
        for p in self.workers:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
