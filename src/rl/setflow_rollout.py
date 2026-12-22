"""P14 Stage 2: budget-conditioned rollout environment over a frozen SetFlow
generator (spec section 2).

Does NOT change `SetFlow.generate()` -- this is a separate code path that
reuses only `SetFlow._solve_candidates` (the frozen, uncached per-round
solver) and `build_generation_keep_mask` (already generic over any number of
simultaneously-active candidates, confirmed by reading
`src/denoiser/setflow_order.py`).

Budget semantics (spec section 1): external budget `B` is an upper bound on
*actual generator calls* (`run_mixed_hidden` invocations), `T=16` calls per
solve, `H = floor(B / T)` is the number of solve "opportunities". `b` is the
number of opportunities remaining INCLUDING the current one; the controller
sees `b` before each solve, decrements after committing. `b == 1` or
`|active| == 1` forces a full commit for that round (no policy call, no
stochastic decision, logprob fixed at 0.0 and excluded from updates).
"""
import math
import random as _random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from src.denoiser.setflow import SetFlow
from src.rl.local_window import assert_initial_state_feasible, eligible_positions, sample_feasible_local_subset

NUM_SCALAR_FEATURES = 12


class NFECounter:
    """Counts actual calls to `backbone.run_mixed_hidden` -- the single choke
    point every Euler step of `_solve_candidates` passes through exactly
    once per iteration (confirmed by reading `setflow.py::_solve_candidates`
    and `dit_continuous.py::run_mixed_hidden`: one full transformer-body
    forward per call, no internal recursion)."""

    def __init__(self) -> None:
        self.count = 0


@contextmanager
def count_generator_calls(model: SetFlow):
    """Monkeypatches `model.backbone.run_mixed_hidden` on this specific model
    INSTANCE only (not the class) for the duration of the context, so it is
    safe for sequential single-model rollouts without affecting any other
    loaded model. Restores the original method on exit even if an exception
    is raised."""
    counter = NFECounter()
    backbone = model.backbone
    original = backbone.run_mixed_hidden

    def wrapped(*args, **kwargs):
        counter.count += 1
        return original(*args, **kwargs)

    backbone.run_mixed_hidden = wrapped
    try:
        yield counter
    finally:
        backbone.run_mixed_hidden = original


@dataclass
class RoundRecord:
    round_idx: int
    active_positions: List[int]
    b_before: int
    H: int
    scalars: torch.Tensor  # (A, NUM_SCALAR_FEATURES) float32, cpu, detached
    token_embeds: torch.Tensor  # (A, E) float32, cpu, detached (frozen generator embeddings)
    endpoint_logp_all: torch.Tensor  # (A,) float32, cpu, detached -- log q[i, argmax_id] for every active candidate
    argmax_ids: torch.Tensor  # (A,) long, cpu
    mask: torch.Tensor  # (A,) bool -- which candidates committed this round
    old_logprob: torch.Tensor  # scalar float32 -- 0.0 if is_forced
    is_forced: bool
    nfe_delta: int


@dataclass
class EpisodeTrace:
    raw_full_ids: List[int]
    reveal_order: List[int]
    rounds: List[RoundRecord]
    requested_budget_B: int
    requested_H: int
    effective_H: int
    actual_rounds: int
    actual_nfe: int
    forced_final_used: bool
    generator_seed: Optional[int]
    mask_seed: Optional[int]
    elapsed_sec: float
    decoded_text: Optional[str] = None


ActionFn = Callable[
    [torch.Tensor, torch.Tensor, int, int, Optional[torch.Generator]],
    tuple,
]


def _extract_observation(
    q: torch.Tensor,
    candidate_positions: List[int],
    length: int,
    b: int,
    H: int,
) -> tuple:
    """`q`: (1, A, V) float32 softmax probs (may be on GPU). Returns
    `(scalars, endpoint_logp_all, argmax_ids)`, all detached float32/long
    CPU tensors -- no generator activations or `q` itself are retained past
    this call."""
    probs = q.detach()[0]  # (A, V)
    top2 = probs.topk(2, dim=-1)
    top1_p = top2.values[:, 0]
    top2_p = top2.values[:, 1]
    argmax_ids = top2.indices[:, 0]
    log_probs = torch.log(probs.clamp_min(1e-12))
    vocab_size = probs.shape[-1]
    entropy = -(probs * log_probs).sum(dim=-1)
    norm_entropy = entropy / math.log(vocab_size)
    margin = top1_p - top2_p
    logp_argmax = torch.gather(log_probs, -1, argmax_ids.unsqueeze(-1)).squeeze(-1)

    A = len(candidate_positions)
    device = probs.device
    pos_t = torch.tensor(candidate_positions, dtype=torch.float32, device=device)
    norm_pos = pos_t / max(length - 1, 1)
    active_count = torch.full((A,), float(A), device=device)
    active_frac = active_count / max(length - 1, 1)
    b_t = torch.full((A,), float(b), device=device)
    H_t = torch.full((A,), float(H), device=device)
    log1p_b = torch.log1p(b_t)
    b_over_A = b_t / max(A, 1)
    A_over_b = active_count / max(b, 1)

    scalars = torch.stack(
        [
            top1_p, norm_entropy, margin, logp_argmax, norm_pos,
            active_count, active_frac, b_t, H_t, log1p_b, b_over_A, A_over_b,
        ],
        dim=-1,
    )
    assert scalars.shape[-1] == NUM_SCALAR_FEATURES
    return scalars.detach().cpu().float(), logp_argmax.detach().cpu().float(), argmax_ids.detach().cpu().long()


def run_budget_episode(
    model: SetFlow,
    budget_B: int,
    action_fn: ActionFn,
    num_flow_steps: int = 16,
    time_schedule: str = "uniform_physical",
    device: str = "cuda",
    generator_seed: Optional[int] = None,
    mask_seed: Optional[int] = None,
    decode_fn: Optional[Callable[[List[int]], str]] = None,
) -> EpisodeTrace:
    """Runs one complete budget-conditioned episode from BOS.

    `action_fn(scalars, token_embeds, b, H, mask_rng) -> (mask, logprob)` is
    called once per NON-forced round; forced rounds (b==1 or |active|==1)
    bypass it entirely (full commit, logprob=0.0, excluded from policy
    updates by construction).

    RNG: `generator_seed` seeds the GLOBAL torch RNG once before the loop
    (mirrors `SetFlow.generate()`'s own `base_seed` convention exactly --
    state evolves naturally across rounds, never reseeded mid-episode).
    `mask_seed` seeds an explicit, independent `torch.Generator` passed to
    every `action_fn` call, so mask sampling never touches / is never
    coupled to the generator-noise stream.
    """
    t_start = time.time()
    length = model.length

    if budget_B < num_flow_steps:
        raise ValueError(
            f"Budget B={budget_B} < num_flow_steps={num_flow_steps}: infeasible "
            f"for a nonempty canvas (at least one solve is always required)."
        )
    requested_H = budget_B // num_flow_steps
    effective_H = min(requested_H, length - 1)
    if effective_H < 1:
        raise ValueError(f"Effective H={effective_H} < 1: infeasible.")

    device_t = torch.device(device)
    if generator_seed is not None:
        torch.manual_seed(generator_seed)
    mask_rng = None
    if mask_seed is not None:
        mask_rng = torch.Generator(device="cpu")
        mask_rng.manual_seed(mask_seed)

    canvas = torch.empty(length, dtype=torch.long, device=device_t)
    known = torch.zeros(length, dtype=torch.bool, device=device_t)
    canvas[0] = model.bos_token_id
    known[0] = True
    reveal_order: List[int] = [0]
    active = set(range(1, length))

    rounds: List[RoundRecord] = []
    b = effective_H
    forced_final_used = False
    round_idx = 0

    with count_generator_calls(model) as counter, torch.no_grad():
        while active:
            candidate_positions = sorted(active)
            is_forced = (b == 1) or (len(candidate_positions) == 1)

            clean_ids = canvas[reveal_order].unsqueeze(0)
            clean_positions_t = torch.tensor(reveal_order, device=device_t, dtype=torch.long).unsqueeze(0)
            candidate_positions_t = torch.tensor(candidate_positions, device=device_t, dtype=torch.long).unsqueeze(0)

            nfe_before = counter.count
            q = model._solve_candidates(
                clean_ids, clean_positions_t, candidate_positions_t,
                num_flow_steps, time_schedule=time_schedule,
            )
            nfe_delta = counter.count - nfe_before
            assert nfe_delta == num_flow_steps, (
                f"expected exactly {num_flow_steps} generator calls for this "
                f"solve, measured {nfe_delta}"
            )

            scalars, endpoint_logp_all, argmax_ids = _extract_observation(
                q, candidate_positions, length, b, effective_H
            )
            token_embeds = model.backbone.vocab_embed(argmax_ids.to(device_t)).detach().float().cpu()

            if is_forced:
                mask = torch.ones(len(candidate_positions), dtype=torch.bool)
                old_logprob = torch.tensor(0.0)
                if b == 1 and len(candidate_positions) > 1:
                    forced_final_used = True
            else:
                mask, old_logprob = action_fn(scalars, token_embeds, b, effective_H, mask_rng)
                if not bool(mask.any()):
                    raise RuntimeError(
                        "action_fn produced an empty mask for a non-forced "
                        "round; the nonempty-Bernoulli distribution must "
                        "never assign nonzero probability to the empty mask."
                    )

            mask = mask.to(dtype=torch.bool)
            committed_idx = sorted(
                candidate_positions[i] for i in range(len(candidate_positions)) if bool(mask[i])
            )
            committed_idx_t = torch.tensor(committed_idx, device=device_t, dtype=torch.long)
            assert not bool(known[committed_idx_t].any()), "recommit detected"
            # Map committed absolute positions back to their index within
            # `candidate_positions` to select the matching argmax ids --
            # `candidate_positions` is already sorted ascending, so this is
            # just `mask`'s True positions, but committed_idx was re-sorted
            # defensively above in case a future action_fn returns an
            # out-of-order mask semantics; keep the two derivations consistent.
            committed_mask_idx = [candidate_positions.index(p) for p in committed_idx]
            canvas[committed_idx_t] = argmax_ids[committed_mask_idx].to(device_t)
            known[committed_idx_t] = True
            reveal_order.extend(committed_idx)
            active -= set(committed_idx)

            rounds.append(
                RoundRecord(
                    round_idx=round_idx,
                    active_positions=candidate_positions,
                    b_before=b,
                    H=effective_H,
                    scalars=scalars,
                    token_embeds=token_embeds,
                    endpoint_logp_all=endpoint_logp_all,
                    argmax_ids=argmax_ids,
                    mask=mask.cpu(),
                    old_logprob=old_logprob.detach().cpu(),
                    is_forced=is_forced,
                    nfe_delta=nfe_delta,
                )
            )
            round_idx += 1
            b = max(b - 1, 0)

        total_nfe = counter.count

    assert bool(known.all()), "generation finished with unresolved positions"
    assert len(reveal_order) == len(set(reveal_order)) == length, (
        "reveal order must cover every position exactly once"
    )
    if total_nfe > budget_B:
        raise AssertionError(f"actual NFE {total_nfe} exceeds budget B={budget_B}")

    raw_full_ids = canvas.detach().cpu().tolist()
    decoded_text = decode_fn(raw_full_ids[1:]) if decode_fn is not None else None

    return EpisodeTrace(
        raw_full_ids=raw_full_ids,
        reveal_order=list(reveal_order),
        rounds=rounds,
        requested_budget_B=budget_B,
        requested_H=requested_H,
        effective_H=effective_H,
        actual_rounds=len(rounds),
        actual_nfe=total_nfe,
        forced_final_used=forced_final_used,
        generator_seed=generator_seed,
        mask_seed=mask_seed,
        elapsed_sec=time.time() - t_start,
        decoded_text=decoded_text,
    )


# ---------------------------------------------------------------------------
# P14a: local-window candidate-restriction experiment (spec section 2).
#
# A SEPARATE, evaluation-only code path -- does not modify `run_budget_episode`
# above, `SetFlow.generate()`, or any existing baseline. Tests whether
# restricting which positions `_solve_candidates` is even ASKED about (not
# just which get committed) changes coherence/repetition/latency at an
# otherwise-identical commit schedule (same k=ceil(A/b) as the existing
# random all-active baseline). No learned policy, no reward, no logprob --
# positions are chosen by uniform random sampling only (`src.rl.local_window`),
# subject to a feasibility guard that prevents the window constraint from
# ever stranding a position (see that module for the full contract).
# ---------------------------------------------------------------------------


@dataclass
class LocalWindowRoundRecord:
    round_idx: int
    b_before: int
    W: int
    eligible_positions: List[int]
    committed_positions: List[int]
    rejections: int
    used_fallback: bool
    nfe_delta: int


@dataclass
class LocalWindowEpisodeTrace:
    raw_full_ids: List[int]
    reveal_order: List[int]
    rounds: List[LocalWindowRoundRecord]
    requested_H: int
    effective_H: int
    W: int
    actual_rounds: int
    actual_nfe: int
    generator_seed: Optional[int]
    selector_seed: Optional[int]
    elapsed_sec: float
    decoded_text: Optional[str] = None
    total_rejections: int = 0
    total_fallback_rounds: int = 0


def run_local_window_episode(
    model: SetFlow,
    H: int,
    W: int,
    num_flow_steps: int = 16,
    time_schedule: str = "uniform_physical",
    device: str = "cuda",
    generator_seed: Optional[int] = None,
    selector_seed: Optional[int] = None,
    decode_fn: Optional[Callable[[List[int]], str]] = None,
    max_retries: int = 50,
) -> LocalWindowEpisodeTrace:
    """Runs one complete local-window episode from BOS. `H` is given
    directly (not derived from an NFE cap) -- this experiment's arms are
    defined by fixed `H` values (32, 64) with `W` restricting the SOLVE
    candidate set, not the budget semantics of the learned-policy path.

    RNG: `generator_seed` seeds the GLOBAL torch RNG once before the loop
    (identical convention to `run_budget_episode`'s `base_seed`).
    `selector_seed` seeds an INDEPENDENT `random.Random` instance used only
    by `sample_feasible_local_subset` -- deliberately a different RNG class
    (`random.Random`, not `torch.Generator`) and a different parameter name
    from `run_budget_episode`'s `mask_seed`, per spec: "Keep this
    fixed-cardinality evaluation separate from the learned nonempty
    Bernoulli sampler and its log probability." Different candidate shapes
    between this arm and the all-active control consume `torch.randn`
    noise differently, so matching `generator_seed` values across arms does
    NOT imply identical per-position noise -- only that both start from the
    same seed.
    """
    t_start = time.time()
    length = model.length

    requested_H = H
    effective_H = min(H, length - 1)
    if effective_H < 1:
        raise ValueError(f"Effective H={effective_H} < 1: infeasible.")

    assert_initial_state_feasible(length, effective_H, W)

    device_t = torch.device(device)
    if generator_seed is not None:
        torch.manual_seed(generator_seed)
    rng = _random.Random(selector_seed)

    canvas = torch.empty(length, dtype=torch.long, device=device_t)
    known = torch.zeros(length, dtype=torch.bool, device=device_t)
    canvas[0] = model.bos_token_id
    known[0] = True
    reveal_order: List[int] = [0]
    U = set(range(1, length))

    rounds: List[LocalWindowRoundRecord] = []
    b = effective_H
    round_idx = 0
    total_rejections = 0
    total_fallback_rounds = 0

    with count_generator_calls(model) as counter, torch.no_grad():
        while U:
            elig = eligible_positions(U, W)
            committed, stats = sample_feasible_local_subset(U, W, b, rng, max_retries=max_retries)

            clean_ids = canvas[reveal_order].unsqueeze(0)
            clean_positions_t = torch.tensor(reveal_order, device=device_t, dtype=torch.long).unsqueeze(0)
            eligible_positions_t = torch.tensor(elig, device=device_t, dtype=torch.long).unsqueeze(0)

            nfe_before = counter.count
            q = model._solve_candidates(
                clean_ids, clean_positions_t, eligible_positions_t,
                num_flow_steps, time_schedule=time_schedule,
            )
            nfe_delta = counter.count - nfe_before
            assert nfe_delta == num_flow_steps, (
                f"expected exactly {num_flow_steps} generator calls for this "
                f"solve, measured {nfe_delta}"
            )
            assert q.shape[1] <= W, f"solver received {q.shape[1]} candidates, exceeding window W={W}"

            argmax_ids = q.detach()[0].argmax(dim=-1)  # (len(elig),)
            local_index = {pos: i for i, pos in enumerate(elig)}
            committed_t = torch.tensor(sorted(committed), device=device_t, dtype=torch.long)
            committed_local_idx = [local_index[p] for p in sorted(committed)]
            canvas[committed_t] = argmax_ids[committed_local_idx]
            known[committed_t] = True
            reveal_order.extend(sorted(committed))
            U -= set(committed)

            total_rejections += stats["rejections"]
            total_fallback_rounds += int(stats["used_fallback"])

            rounds.append(
                LocalWindowRoundRecord(
                    round_idx=round_idx, b_before=b, W=W,
                    eligible_positions=elig, committed_positions=sorted(committed),
                    rejections=stats["rejections"], used_fallback=stats["used_fallback"],
                    nfe_delta=nfe_delta,
                )
            )
            round_idx += 1
            b = max(b - 1, 0)

        total_nfe = counter.count

    assert bool(known.all()), "generation finished with unresolved positions"
    assert len(reveal_order) == len(set(reveal_order)) == length, (
        "reveal order must cover every position exactly once"
    )
    assert total_nfe == num_flow_steps * len(rounds), "actual NFE must equal 16 * number of solves"

    raw_full_ids = canvas.detach().cpu().tolist()
    decoded_text = decode_fn(raw_full_ids[1:]) if decode_fn is not None else None

    return LocalWindowEpisodeTrace(
        raw_full_ids=raw_full_ids,
        reveal_order=list(reveal_order),
        rounds=rounds,
        requested_H=requested_H,
        effective_H=effective_H,
        W=W,
        actual_rounds=len(rounds),
        actual_nfe=total_nfe,
        generator_seed=generator_seed,
        selector_seed=selector_seed,
        elapsed_sec=time.time() - t_start,
        decoded_text=decoded_text,
        total_rejections=total_rejections,
        total_fallback_rounds=total_fallback_rounds,
    )
