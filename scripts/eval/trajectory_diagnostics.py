#!/usr/bin/env python
"""P4-0B: opt-in, default-off Euler-trajectory diagnostics for
`AdaptiveBlockFlow.generate`'s free-running numerical sampler.

Does NOT modify `src/denoiser/blockflow.py`. Reuses the exact existing
solver loop (`_solve_flow_round`) by monkey-patching two things from the
outside, both restored in a `finally` block:

1. `src.denoiser.blockflow.apply_gaussian_evidence_residual` -- a bare
   module-level function that `_solve_flow_round` calls by name
   (`apply_gaussian_evidence_residual(logits, z, t_cur, active_mask,
   enabled=..., ...)`, see `src/denoiser/blockflow.py` around line 635).
   Python resolves bare names against the enclosing module's globals at
   CALL time, not at def time, so reassigning
   `blockflow_module.apply_gaussian_evidence_residual` to a wrapper is
   visible to `_solve_flow_round` without touching the source file. The
   wrapper calls the real original function unchanged and returns its
   exact, unmodified return value -- it only *observes* the raw `logits`
   argument and the corrected return value as a side effect, so this is
   mathematically a no-op on model behavior (see
   `tests/test_trajectory_diagnostics_parity.py`).
2. `model._solve_flow_round` itself -- the same external-wrapping
   technique already used by `generate_samples_blockflow.py`'s
   `_wrapped_solve_flow_round` (entropy-at-commit capture) and by
   `tests/test_blockflow_generate_all_active.py`'s
   `_generate_with_active_counts` helper. Captures compact per-Euler-step
   scalar summaries; never dumps full `(N, L, V)` tensors.

Only ever logs compact JSON-serializable scalars/lists of floats -- no
tensor dumps -- to keep output small and avoid GPU memory pressure.
"""
from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

import src.denoiser.blockflow as blockflow_module
from src.denoiser.blockflow import AdaptiveBlockFlow


@dataclass
class StepRecord:
    round_idx: int
    step: int
    t_cur: float
    beta_t: float
    raw_logits_mean: float
    raw_logits_std: float
    raw_logits_max_abs: float
    corrected_logits_mean: float
    corrected_logits_std: float
    corrected_logits_max_abs: float
    relative_residual_magnitude: float  # ||corrected-raw|| / (||raw||+eps), active positions only
    top1_disagreement_frac: float  # raw-argmax vs corrected-argmax, active positions
    commit_entropy_mean: float | None
    commit_max_prob_mean: float | None
    commit_top1_flip_frac: float | None  # vs preceding step within this round
    z_norm_mean: float
    p_theta_norm_mean: float
    euler_update_norm_mean: float
    num_nonfinite: int

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class TrajectoryLog:
    records: list[StepRecord] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"records": [r.as_dict() for r in self.records]}


@contextlib.contextmanager
def install_trajectory_diagnostics(
    model: AdaptiveBlockFlow,
    log: TrajectoryLog,
    rounds_to_record: set[int] | None = None,
):
    """Opt-in diagnostic hook, default OFF (only active inside this `with`
    block). `rounds_to_record`: if given, only Euler steps within these
    round indices (0-based, per `generate()`'s round loop) are recorded --
    use this to cheaply target early/middle/late rounds without recording
    every round. Does not change RNG consumption, NFE, or any equation --
    see `tests/test_trajectory_diagnostics_parity.py` for the parity proof."""
    original_residual_fn = blockflow_module.apply_gaussian_evidence_residual
    original_solve_flow_round = model._solve_flow_round

    # Per-round, per-step scratch state shared between the two patches via
    # closure (reset at the start of each `_solve_flow_round` call).
    state: dict[str, Any] = {"round_idx": -1, "step": -1, "prev_top1": None}

    def _wrapped_solve_flow_round(*args, **kwargs):
        state["round_idx"] += 1
        round_idx = state["round_idx"]
        state["step"] = -1
        state["prev_top1"] = None
        record_this_round = rounds_to_record is None or round_idx in rounds_to_record

        # Re-run the original step loop is NOT an option (would double NFE /
        # change RNG draws for stochastic components) -- instead we hook the
        # per-step callback via a nested wrap of the residual fn (already
        # installed above, module-level) and additionally wrap commit-time
        # p_theta capture by monkeypatching `self.commit_size`-based commit
        # extraction below.  Since `_solve_flow_round`'s internal loop is a
        # plain Python for-loop calling `apply_gaussian_evidence_residual`
        # once per Euler step, our module-level patch already fires once per
        # step within this round -- we just need to also capture p_theta
        # after softmax, which happens AFTER the residual call each step.
        # We get this by re-deriving p_theta from `_corrected_logits` here
        # (identical computation `_solve_flow_round` itself performs,
        # `logits.softmax(dim=-1)`, not a reimplementation of the solver,
        # just mirroring its one-line post-residual softmax for the purpose
        # of a read-only diagnostic snapshot) immediately after each
        # residual-fn call, from within `_wrapped_residual_fn`'s closure.
        if record_this_round:
            commit_size = model.commit_size

            def _per_step_record(raw, corrected, z, t_cur, active_mask):
                state["step"] += 1
                p_theta = corrected.softmax(dim=-1)
                beta_t = float(
                    (t_cur / (1.0 - t_cur).clamp(min=1e-6) ** 2)
                    .clamp(max=model.evidence_max_coeff)
                    .reshape(-1)[0]
                    .item()
                )

                active_flat = active_mask[0]
                raw_active = raw[0][active_flat]
                corrected_active = corrected[0][active_flat]
                diff = corrected_active - raw_active
                raw_norm = raw_active.norm().item()
                relative_residual = diff.norm().item() / (raw_norm + 1e-8)
                top1_raw = raw_active.argmax(dim=-1)
                top1_corrected = corrected_active.argmax(dim=-1)
                disagreement = (
                    (top1_raw != top1_corrected).float().mean().item()
                    if top1_raw.numel() > 0
                    else 0.0
                )

                active_positions = active_flat.nonzero(as_tuple=True)[0]
                commit_positions = active_positions[:commit_size]
                commit_entropy_mean = None
                commit_max_prob_mean = None
                commit_top1_flip_frac = None
                if commit_positions.numel() > 0:
                    commit_probs = p_theta[0, commit_positions]
                    ent = -(
                        commit_probs * torch.log(commit_probs.clamp_min(1e-12))
                    ).sum(dim=-1)
                    commit_entropy_mean = ent.mean().item()
                    commit_max_prob_mean = commit_probs.max(dim=-1).values.mean().item()
                    commit_top1 = commit_probs.argmax(dim=-1)
                    if state["prev_top1"] is not None and state[
                        "prev_top1"
                    ].shape == commit_top1.shape:
                        commit_top1_flip_frac = (
                            (commit_top1 != state["prev_top1"]).float().mean().item()
                        )
                    state["prev_top1"] = commit_top1

                z_active = z[0][active_flat]
                p_theta_active = p_theta[0][active_flat]
                euler_update = (p_theta_active - z_active) / (
                    1.0 - t_cur
                ).clamp(min=1e-6)

                all_tensors = [
                    raw_active,
                    corrected_active,
                    z_active,
                    p_theta_active,
                    euler_update,
                ]
                num_nonfinite = sum(
                    int((~torch.isfinite(t)).sum().item()) for t in all_tensors
                )

                log.records.append(
                    StepRecord(
                        round_idx=round_idx,
                        step=state["step"],
                        t_cur=float(t_cur.reshape(-1)[0].item()),
                        beta_t=beta_t,
                        raw_logits_mean=raw_active.mean().item(),
                        raw_logits_std=raw_active.std().item(),
                        raw_logits_max_abs=raw_active.abs().max().item(),
                        corrected_logits_mean=corrected_active.mean().item(),
                        corrected_logits_std=corrected_active.std().item(),
                        corrected_logits_max_abs=corrected_active.abs().max().item(),
                        relative_residual_magnitude=relative_residual,
                        top1_disagreement_frac=disagreement,
                        commit_entropy_mean=commit_entropy_mean,
                        commit_max_prob_mean=commit_max_prob_mean,
                        commit_top1_flip_frac=commit_top1_flip_frac,
                        z_norm_mean=z_active.norm(dim=-1).mean().item(),
                        p_theta_norm_mean=p_theta_active.norm(dim=-1).mean().item(),
                        euler_update_norm_mean=euler_update.norm(dim=-1).mean().item(),
                        num_nonfinite=num_nonfinite,
                    )
                )

            state["_record_fn"] = _per_step_record
        else:
            state["_record_fn"] = None

        return original_solve_flow_round(*args, **kwargs)

    def _wrapped_residual_fn(logits, z, t_cur, active_mask, **kwargs):
        corrected = original_residual_fn(logits, z, t_cur, active_mask, **kwargs)
        record_fn = state.get("_record_fn")
        if record_fn is not None:
            record_fn(logits, corrected, z, t_cur, active_mask)
        return corrected

    blockflow_module.apply_gaussian_evidence_residual = _wrapped_residual_fn
    model._solve_flow_round = _wrapped_solve_flow_round
    try:
        yield log
    finally:
        blockflow_module.apply_gaussian_evidence_residual = original_residual_fn
        model._solve_flow_round = original_solve_flow_round


def save_trajectory_log(log: TrajectoryLog, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log.as_dict(), indent=2) + "\n")
