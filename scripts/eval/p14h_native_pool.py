"""P14h Phase 1: `NativeRolloutPool` -- a sibling of `ParallelRolloutPool`
for the policy-free "native" arm (the frozen generator's own default
behavior, no adaptive-commitment policy at all).

`ParallelRolloutPool` (`src/rl/parallel_rollout.py`) only supports
`rollout_mode in {"budget", "local_adaptive"}` and always constructs a
`BudgetMaskPolicy` per worker -- native has no policy to construct, so this
is a new, much smaller sibling rather than a third mode bolted onto the
production training pool (which this phase must not modify).

Mirrors `ParallelRolloutPool`'s proven eval-safe primitives: spawn-context
persistent per-GPU worker processes (frozen generator loaded once, stays
resident across every dispatched sample), A40 device assertion, and result
reassembly by `sample_id` -- never completion order -- the exact property
that makes seed dispatch worker-independent there.
"""
import multiprocessing as mp

import torch

from scripts.eval.generate_samples_setflow_budget import _run_native
from src.rl.setflow_checkpoint import load_frozen_setflow_generator


def _worker_loop(gpu_index, checkpoint_path, config_path, expected_batch, task_queue, result_queue):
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

    while True:
        task = task_queue.get()
        if task is None:
            break
        sample_id, seed = task
        try:
            record = _run_native(model, tokenizer, seed, requested_budget_nfe=None)
            result_queue.put((sample_id, record))
        except Exception as e:  # noqa: BLE001 -- surface worker exceptions rather than hanging
            result_queue.put((sample_id, e))


class NativeRolloutPool:
    def __init__(self, num_gpus, checkpoint_path, config_path, expected_batch, num_workers=None):
        if num_gpus > torch.cuda.device_count():
            raise ValueError(
                f"Requested num_gpus={num_gpus} but only {torch.cuda.device_count()} CUDA device(s) are visible."
            )
        num_workers = num_workers or num_gpus
        ctx = mp.get_context("spawn")
        self.task_queue = ctx.Queue()
        self.result_queue = ctx.Queue()
        self.workers = []
        for worker_idx in range(num_workers):
            gpu_index = worker_idx % num_gpus
            p = ctx.Process(
                target=_worker_loop,
                args=(gpu_index, checkpoint_path, config_path, expected_batch, self.task_queue, self.result_queue),
                daemon=True,
            )
            p.start()
            self.workers.append(p)

    def run_batch(self, sample_id_seed_pairs):
        """`sample_id_seed_pairs`: `[(sample_id, seed), ...]`. Returns
        `{sample_id: record}`, reassembled by `sample_id` -- never by
        completion order -- matching `ParallelRolloutPool.run_group`'s
        guarantee that seed dispatch never depends on worker identity or
        arrival order."""
        for sample_id, seed in sample_id_seed_pairs:
            self.task_queue.put((sample_id, seed))

        results = {}
        for _ in range(len(sample_id_seed_pairs)):
            sample_id, payload = self.result_queue.get()
            if sample_id == "__worker_error__":
                self.shutdown()
                raise RuntimeError(f"Native rollout worker failed to start: {payload}")
            if isinstance(payload, Exception):
                self.shutdown()
                raise RuntimeError(f"Native rollout worker raised during sample {sample_id}: {payload}") from payload
            results[sample_id] = payload
        return results

    def shutdown(self):
        for _ in self.workers:
            self.task_queue.put(None)
        for p in self.workers:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
