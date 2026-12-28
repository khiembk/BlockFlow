"""P14i Phase C: TRUE native-schedule reference -- a schedule-only (no Euler
solve) reimplementation of the generator's own `ranked_first_hitting_grid`
planner, replacing a Phase A bug where this file actually measured an
already-TRAINED adaptive policy (`outputs/p14g/mlp/policy_step600.pt`,
replayed through `run_local_adaptive_episode` with `H=85`/`W=16` -- the
adaptive-policy machinery, which the real native planner does not use at
all) and mislabeled it "native". Every schedule statistic this file produces
now comes from the frozen generator's actual planning logic
(`src/denoiser/setflow.py::SetFlow.generate()`, lines ~536-553), reusing its
exact functions verbatim rather than reimplementing the math:

  torch.manual_seed(schedule_seed)
  T = model.order_schedule.compute_first_hitting_times(batch_size=1, length=model.length, device=device, dtype=torch.float64)[0]
  ranked = sorted(range(1, model.length), key=lambda i: (-float(T[i]), i))   # BOS excluded, ties -> ascending index
  bin_id = (model.order_grid_steps * (1.0 - T)).floor().long().clamp(0, model.order_grid_steps - 1)
  groups = plan_ranked_first_hitting_grid(ranked, bin_id, model.max_window)

`T` comes from a closed-form `StaggeredNoise` draw (`src/noise_schedule/noise_schedules.py`)
-- no backbone forward pass, no Euler solve, needed at all for schedule
statistics. `model.length`/`desired_window`/`max_window`/`order_grid_steps`/
`num_flow_steps` are read directly off the loaded checkpoint (never assumed
defaults) -- confirmed for the P11 150M checkpoint: length=128,
desired_window=4, max_window=8, order_grid_steps=128, num_flow_steps=16.

Frontier-hit/offset metrics use the shared definitions in
`p14i_c_schedule_metrics.py` (same module used by `p14i_schedule_simulator.py`).
"""
import json
import os

import torch

from scripts.eval.p14i_c_schedule_metrics import frontier_hit, offsets_from_frontier
from src.denoiser.setflow_order import plan_ranked_first_hitting_grid
from src.rl.setflow_checkpoint import load_frozen_setflow_generator

CKPT = (
    "/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/"
    "setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
)
N_SCHEDULES = 100_000
BASE_SCHEDULE_SEED = 2815860  # reuses the already-exercised P14i seed range
N_VERIFY_SEEDS = 8
OUT_DIR = "outputs/p14i/phase_c/simulation"
OUT_PATH = f"{OUT_DIR}/native_schedule_reference.json"
VERIFY_OUT_PATH = f"{OUT_DIR}/native_vs_real_generate_verification.json"
REAL_MEASURED_MEAN_NFE_PATH = "outputs/p14h/phase1/native/native_n1000.json"
NFE_DISCREPANCY_TOLERANCE = 5.0  # NFE units (~0.3 rounds at num_flow_steps=16)


def draw_schedule(model, schedule_seed, device):
    """Pure schedule draw: NO backbone forward pass, NO Euler solve.
    Returns `groups`: list[list[int]], each inner list a round's committed
    absolute positions in the planner's own emitted order."""
    torch.manual_seed(schedule_seed)
    T = model.order_schedule.compute_first_hitting_times(
        batch_size=1, length=model.length, device=device, dtype=torch.float64
    )[0]
    ranked_target_positions = sorted(range(1, model.length), key=lambda i: (-float(T[i]), i))
    r = 1.0 - T
    bin_id = (model.order_grid_steps * r).floor().long().clamp(0, model.order_grid_steps - 1)
    groups = plan_ranked_first_hitting_grid(ranked_target_positions, bin_id, model.max_window)
    return groups


def assert_valid_schedule(groups, length):
    seen = set()
    for g in groups:
        assert len(g) > 0, f"empty group in schedule: {groups}"
        assert 0 not in g, f"BOS (position 0) scheduled in a group: {groups}"
        for p in g:
            assert p not in seen, f"position {p} committed twice across groups: {groups}"
            seen.add(p)
    assert seen == set(range(1, length)), (
        f"schedule does not cover range(1,{length}) exactly once: "
        f"missing={set(range(1, length)) - seen}, extra={seen - set(range(1, length))}"
    )


def aggregate_metrics(all_schedules):
    total_rounds = 0
    commit_sizes = []
    frontier_hits = 0
    total_rounds_for_hitrate = 0
    offsets = []
    for groups in all_schedules:
        total_rounds += len(groups)
        U = set()
        for g in groups:
            U |= set(g)
        for g in groups:
            f = min(U)
            commit_sizes.append(len(g))
            total_rounds_for_hitrate += 1
            if frontier_hit(f, g):
                frontier_hits += 1
            offsets.extend(offsets_from_frontier(f, g))
            U -= set(g)  # update only after measuring the entire group
    n_schedules = len(all_schedules)
    return {
        "n_schedules": n_schedules,
        "mean_rounds": total_rounds / n_schedules,
        "mean_commit_size": sum(commit_sizes) / len(commit_sizes),
        "frontier_hit_rate": frontier_hits / total_rounds_for_hitrate,
        "mean_offset": sum(offsets) / len(offsets),
        "fraction_offset_ge8": sum(1 for o in offsets if o >= 8) / len(offsets),
        "n_committed_positions": len(offsets),
        "note": "full_window_commit_hit has no meaning for native (unbounded eligible set), omitted",
    }


def verify_against_real_generate(model, device, n_seeds=N_VERIFY_SEEDS):
    """Runs the REAL model.generate() (actual Euler solve -- the only real
    GPU compute in this whole phase) for a handful of fixed seeds, capturing
    its internal `plan_ranked_first_hitting_grid` call via a monkeypatch of
    the name as imported into `src.denoiser.setflow`'s own namespace, and
    asserts the schedule-only reimplementation produces byte-identical
    groups for the same seed."""
    import src.denoiser.setflow as setflow_module

    captured = {}
    real_plan_fn = setflow_module.plan_ranked_first_hitting_grid

    def _tracing_plan_fn(ranked_positions, bin_id, max_window):
        groups = real_plan_fn(ranked_positions, bin_id, max_window)
        captured["groups"] = [list(g) for g in groups]
        return groups

    results = []
    all_ok = True
    setflow_module.plan_ranked_first_hitting_grid = _tracing_plan_fn
    try:
        for i in range(n_seeds):
            seed = BASE_SCHEDULE_SEED + i
            captured.clear()
            out = model.generate(
                batch_size=1, device=device, base_seed=seed, schedule_seed=seed,
                planner="ranked_first_hitting_grid", num_flow_steps=model.num_flow_steps,
                time_schedule="uniform_physical", return_dict_in_generate=True,
            )
            real_groups = captured["groups"]
            my_groups = draw_schedule(model, seed, device)
            groups_match = real_groups == my_groups
            nfe_match = out.nfe == model.num_flow_steps * len(my_groups)
            rounds_match = out.num_rounds == len(my_groups)
            ok = groups_match and nfe_match and rounds_match
            all_ok = all_ok and ok
            results.append({
                "seed": seed, "groups_match": groups_match, "nfe_match": nfe_match,
                "rounds_match": rounds_match, "ok": ok,
                "real_num_rounds": out.num_rounds, "my_num_rounds": len(my_groups),
                "real_nfe": out.nfe, "my_predicted_nfe": model.num_flow_steps * len(my_groups),
            })
            print(f"[verify] seed={seed} ok={ok}")
    finally:
        setflow_module.plan_ranked_first_hitting_grid = real_plan_fn

    report = {"n_seeds": n_seeds, "all_ok": all_ok, "per_seed": results}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(VERIFY_OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    if not all_ok:
        raise SystemExit(f"NATIVE-VS-REAL-GENERATE VERIFICATION FAILED -- see {VERIFY_OUT_PATH}")
    print(f"[verify] ALL {n_seeds} SEEDS MATCH REAL model.generate() EXACTLY -- wrote {VERIFY_OUT_PATH}")


def cross_check_nfe(mean_rounds, num_flow_steps):
    predicted_mean_nfe = num_flow_steps * mean_rounds
    with open(REAL_MEASURED_MEAN_NFE_PATH) as f:
        real_data = json.load(f)
    real_mean_nfe = real_data["metadata"]["mean_nfe"]
    discrepancy = abs(predicted_mean_nfe - real_mean_nfe)
    print(f"[nfe cross-check] predicted_mean_nfe={predicted_mean_nfe:.4f} "
          f"real_measured_mean_nfe={real_mean_nfe:.4f} discrepancy={discrepancy:.4f}")
    if discrepancy > NFE_DISCREPANCY_TOLERANCE:
        raise SystemExit(
            f"NFE DISCREPANCY TOO LARGE: predicted={predicted_mean_nfe:.4f} vs "
            f"real={real_mean_nfe:.4f} (diff={discrepancy:.4f} > tol={NFE_DISCREPANCY_TOLERANCE}) "
            f"-- resolve before bulk evaluation"
        )
    return {"predicted_mean_nfe": predicted_mean_nfe, "real_measured_mean_nfe": real_mean_nfe,
            "discrepancy": discrepancy, "tolerance": NFE_DISCREPANCY_TOLERANCE}


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    loaded = load_frozen_setflow_generator(checkpoint_path=CKPT, config_path=None, expected_batch=130000, device=device)
    model = loaded.model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    resolved_config = {
        "length": model.length, "desired_window": model.desired_window,
        "max_window": model.max_window, "order_grid_steps": model.order_grid_steps,
        "num_flow_steps": model.num_flow_steps, "checkpoint_sha256": loaded.checkpoint_sha256,
        "checkpoint_batch": loaded.batch,
    }
    assert all(v is not None for v in resolved_config.values()), f"unresolved config: {resolved_config}"
    print(f"[resolved config] {json.dumps(resolved_config, indent=2)}")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/resolved_native_config.json", "w") as f:
        json.dump(resolved_config, f, indent=2)

    # Hard gate: verify against the real generator before trusting the bulk run.
    verify_against_real_generate(model, device)

    all_schedules = []
    for i in range(N_SCHEDULES):
        seed = BASE_SCHEDULE_SEED + i
        groups = draw_schedule(model, seed, device)
        assert_valid_schedule(groups, model.length)
        all_schedules.append(groups)
        if (i + 1) % 20000 == 0:
            print(f"{i + 1}/{N_SCHEDULES} schedules done")

    metrics = aggregate_metrics(all_schedules)
    print(json.dumps(metrics, indent=2))

    nfe_check = cross_check_nfe(metrics["mean_rounds"], model.num_flow_steps)

    with open(OUT_PATH, "w") as f:
        json.dump({
            "checkpoint": CKPT, "n_schedules": N_SCHEDULES, "base_schedule_seed": BASE_SCHEDULE_SEED,
            "resolved_config": resolved_config, "metrics": metrics, "nfe_cross_check": nfe_check,
        }, f, indent=2)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
