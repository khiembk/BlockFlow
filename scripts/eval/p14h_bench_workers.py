"""P14h Phase 1: benchmark 1/2/4 workers-per-GPU for the sharded eval
launcher, with per-process CPU-thread capping applied before any pool is
constructed.

A prior ad-hoc sharded eval (8 independent subprocesses, no pool) found
generation is CPU/Python-bound (1-3% GPU util in serial) and only got ~2x
real speedup from 8-way sharding because each subprocess defaulted to
~146 uncapped PyTorch threads, oversubscribing a 48-core host ~24x. A
separate, unrelated finding (P14f, same `ParallelRolloutPool` but during
TRAINING) found 2->4 workers/GPU nearly doubled wall time per episode
because the GPU was already 97-98% compute-saturated. These don't
obviously reconcile (different mechanisms, different regimes) -- this
benchmark applies the CPU-thread fix AND uses the real pool, and actually
measures for THIS workload (pure eval, no backward pass), rather than
assuming either prior finding transfers.

Since `multiprocessing.get_context("spawn")` re-execs the interpreter in
each child, setting `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS`
in this process's environment BEFORE constructing a pool correctly caps
every worker's BLAS thread pool at init time -- no change to
`src/rl/parallel_rollout.py` needed.
"""
import json
import os
import subprocess
import threading
import time

BASE_SEED = 2815860
WARMUP_OFFSET = 1_000_000  # unambiguously outside [0,1000) sample-id space
BENCH_IDS = list(range(150, 158))  # 8 real, needed IDs -- never thrown away
CONFIGS = [2, 4, 8]  # total workers across 2 GPUs -> 1, 2, 4 per GPU


def set_cpu_thread_caps(num_workers: int, total_cores: int = 48) -> str:
    cap = str(max(1, total_cores // num_workers))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = cap
    return cap


def _sample_gpu_memory(stop_event, samples, interval=0.5):
    while not stop_event.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=True, timeout=5,
            ).stdout.strip().splitlines()
            samples.append([tuple(int(x) for x in line.split(", ")) for line in out])
        except Exception:
            pass
        stop_event.wait(interval)


def run_one_config(num_workers, pool_factory, dispatch_fn):
    """`pool_factory(num_workers) -> pool` and `dispatch_fn(pool, seeds) ->
    {relative_index: record}` are supplied by the caller so this benchmark
    works identically for a `ParallelRolloutPool` (local_adaptive) arm or a
    `NativeRolloutPool` (native) arm."""
    cap = set_cpu_thread_caps(num_workers)
    pool = pool_factory(num_workers)
    try:
        dispatch_fn(pool, [BASE_SEED - WARMUP_OFFSET + i for i in range(num_workers)])  # throwaway warmup

        mem_samples = []
        stop_event = threading.Event()
        sampler = threading.Thread(target=_sample_gpu_memory, args=(stop_event, mem_samples), daemon=True)
        sampler.start()
        t0 = time.time()
        results = dispatch_fn(pool, [BASE_SEED + sid for sid in BENCH_IDS])
        elapsed = time.time() - t0
        stop_event.set()
        sampler.join(timeout=2)
    finally:
        pool.shutdown()

    flat_used = [u for sample in mem_samples for u, _ in sample]
    gpu_total = mem_samples[0][0][1] if mem_samples else 0
    return {
        "num_workers": num_workers, "workers_per_gpu": num_workers // 2, "cpu_thread_cap": cap,
        "wall_elapsed_sec": elapsed, "samples_per_sec": len(BENCH_IDS) / elapsed,
        "peak_gpu_memory_used_mib": max(flat_used, default=0), "gpu_total_mib": gpu_total,
        "records": {sid: results[BASE_SEED + sid] for sid in BENCH_IDS},
    }


def pick_best_config(config_results, max_mem_fraction=0.9, tie_break_pct=0.05):
    """Discard crashed/>90%-GPU-mem configs and any whose records don't
    byte-match the other survivors (generation is fully seed-deterministic,
    so all surviving configs should reproduce identical output for the
    same seeds -- a mismatch indicates a correctness bug in that config,
    not real variance). Among survivors, pick highest samples/sec,
    breaking ties within `tie_break_pct` by larger memory headroom."""
    survivors = []
    reference_texts = None
    for cfg in config_results:
        if cfg.get("crashed"):
            continue
        if cfg["gpu_total_mib"] and cfg["peak_gpu_memory_used_mib"] / cfg["gpu_total_mib"] > max_mem_fraction:
            continue
        texts = {sid: rec["decoded_text"] for sid, rec in cfg["records"].items()}
        if reference_texts is None:
            reference_texts = texts
        elif texts != reference_texts:
            cfg["byte_mismatch"] = True
            continue
        survivors.append(cfg)
    if not survivors:
        raise RuntimeError("No surviving worker-count config -- all crashed, exceeded GPU memory, or mismatched.")
    best = max(survivors, key=lambda c: c["samples_per_sec"])
    best_rate = best["samples_per_sec"]
    close = [c for c in survivors if c["samples_per_sec"] >= best_rate * (1 - tie_break_pct)]
    if len(close) > 1:
        best = max(close, key=lambda c: c["gpu_total_mib"] - c["peak_gpu_memory_used_mib"])
    return best


def write_report(output_path, config_results, chosen):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    slim = [
        {k: v for k, v in cfg.items() if k != "records"}
        for cfg in config_results
    ]
    chosen_slim = {k: v for k, v in chosen.items() if k != "records"}
    payload = {"configs": slim, "chosen": chosen_slim}
    tmp = output_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, output_path)
    return payload
