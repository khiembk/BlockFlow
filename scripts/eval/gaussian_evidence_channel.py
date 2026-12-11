"""P1 of the Gaussian-evidence task (see `docs/blockflow_gaussian_evidence_audit.md`
and `docs/blockflow_gaussian_evidence_results.md`): cheapest no-retraining test
of whether the *local Gaussian-only* channel posterior -- computable in closed
form from `z_t` alone, with no network -- already carries information beyond
what the trained `AdaptiveBlockFlow` network's own posterior extracts from the
same `z_t`.

Formula (derived/verified in `tests/test_gaussian_evidence_channel.py`): under
the training interpolant `z_t = (1-t)*x0 + t*one_hot(y)`, `x0 ~ N(0, I_V)`,
    log p(z_t | y=v) = const(z_t, t) + beta(t) * z_t[v],   beta(t) = t/(1-t)^2
so under a uniform prior on `y`, `p_channel = softmax(beta(t) * z_t)` is the
EXACT local-Gaussian-only posterior (no approximation).

This module builds the real training interpolant via `AdaptiveBlockFlow`'s own
`_prepare_inputs` (not reimplemented) with a forced full-active mask override
(no committed-context block structure -- every valid token position is scored,
matching `window_size=None`'s default full-active scoring, see P0 audit item 1)
so the model-vs-channel comparison runs on identical `z_t`/masks for both.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from src.denoiser.blockflow import AdaptiveBlockFlow


def beta_of_t(t: torch.Tensor) -> torch.Tensor:
    return t / (1 - t) ** 2


def channel_posterior(continuous_states: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Exact local-Gaussian-only posterior under a uniform token prior.
    `continuous_states`: (B, L, V). `t`: broadcastable to (B, L, 1)."""
    beta = beta_of_t(t)
    if beta.dim() == continuous_states.dim() - 1:
        beta = beta[..., None]
    logits = beta * continuous_states
    return F.softmax(logits, dim=-1)


@contextlib.contextmanager
def force_full_active_revelation(model: AdaptiveBlockFlow):
    """Temporarily overrides `_sample_revelation_masks` so every valid,
    non-context token position is active and none is committed -- i.e. the
    "k=0 round" case, consistent with `window_size=None`'s default full-active
    scoring (P0 audit item 1). Lets the test reuse the model's REAL
    `_prepare_inputs` (interpolant, attention-mask, tokens_mask construction)
    unmodified, rather than duplicating that logic."""
    original = model._sample_revelation_masks

    def _forced(input_ids, attention_mask, context_mask):
        target_valid = attention_mask & ~context_mask
        committed_mask = torch.zeros_like(target_valid)
        active_mask = target_valid
        clean_mask = context_mask & attention_mask
        position_idx = torch.arange(
            input_ids.shape[1], device=input_ids.device
        )[None, :].expand(input_ids.shape[0], -1)
        return committed_mask, active_mask, clean_mask, position_idx

    model._sample_revelation_masks = _forced
    try:
        yield
    finally:
        model._sample_revelation_masks = original


@dataclass
class TimeBinDiagnostics:
    tau: float
    t: float
    num_positions: int
    top1_accuracy: float
    nll: float
    entropy: float
    mean_confidence: float
    calibration_gap: float  # |mean_confidence - top1_accuracy|

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _diagnostics_from_posterior(
    posterior: torch.Tensor,  # (B, L, V)
    target_ids: torch.Tensor,  # (B, L)
    valid_mask: torch.Tensor,  # (B, L) bool
    tau: float,
    t: float,
) -> TimeBinDiagnostics:
    valid_mask = valid_mask.bool()
    flat_posterior = posterior[valid_mask]  # (N, V)
    flat_targets = target_ids[valid_mask]  # (N,)
    n = flat_posterior.shape[0]
    assert n > 0, "no valid positions in this time bin"

    target_probs = flat_posterior.gather(-1, flat_targets[:, None]).squeeze(-1)
    nll = -torch.log(target_probs.clamp_min(1e-12)).mean().item()

    top1 = flat_posterior.argmax(dim=-1)
    acc = (top1 == flat_targets).float().mean().item()

    entropy = -(flat_posterior * torch.log(flat_posterior.clamp_min(1e-12))).sum(-1)
    mean_entropy = entropy.mean().item()

    confidence = flat_posterior.max(dim=-1).values
    mean_confidence = confidence.mean().item()

    return TimeBinDiagnostics(
        tau=tau,
        t=t,
        num_positions=n,
        top1_accuracy=acc,
        nll=nll,
        entropy=mean_entropy,
        mean_confidence=mean_confidence,
        calibration_gap=abs(mean_confidence - acc),
    )


@dataclass
class ChannelVsModelResult:
    tau: float
    t_mapped: float
    channel: TimeBinDiagnostics
    model: TimeBinDiagnostics | None  # None if model unavailable -> "NOT RUN"

    def as_dict(self) -> dict[str, Any]:
        return {
            "tau": self.tau,
            "t_mapped": self.t_mapped,
            "channel": self.channel.as_dict(),
            "model": self.model.as_dict() if self.model is not None else "NOT RUN",
        }


def run_channel_vs_model_at_tau(
    model: AdaptiveBlockFlow,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tau: float,
    base_seed: int,
    device: torch.device,
    skip_model_posterior: bool = False,
    force_full_active: bool = True,
) -> ChannelVsModelResult:
    """Builds the exact training interpolant (`model._prepare_inputs`, real
    code, not reimplemented) at a fixed `tau` (mapped to `t` via the model's
    real `self._time_reparam.tau_to_t`), computes the closed-form Gaussian
    channel posterior AND (unless `skip_model_posterior`) the full network's
    own posterior on the IDENTICAL `z_t`/masks, and returns both sets of
    diagnostics for direct comparison. `model` is always required (even to
    skip the model posterior) since it supplies `_time_reparam` and
    `_prepare_inputs` -- the channel formula on its own still needs the real
    vocab-aware tau->t mapping and interpolant construction. Set
    `skip_model_posterior=True` and label the result "NOT RUN" in reporting
    if a trained checkpoint could not be loaded (see module docstring).

    `force_full_active=True` (default) scores every valid position at the
    SAME global time `t`, with zero committed/clean context -- the cleanest
    apples-to-apples channel-vs-model comparison, but an input configuration
    the model never sees during `isolated_blocks` training (which always
    scores only one `commit_size`-token active block at a time, with
    preceding committed context left clean). `force_full_active=False` uses
    the model's REAL (randomly sampled) committed/active block split instead
    -- training-distribution-faithful, at the cost of scoring fewer positions
    per call (one block's worth, not the whole sequence) and losing the
    `force_full_active_revelation` determinism guarantee (the real
    `_sample_revelation_masks` still calls `torch.rand` once per call, seeded
    by `base_seed` beforehand for reproducibility across repeated calls with
    the same seed, but not identical across `tau` values in the same run)."""
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device).bool()
    context_mask = torch.zeros_like(attention_mask)

    torch.manual_seed(base_seed)
    tau_tensor = torch.full(
        (input_ids.shape[0],), float(tau), device=device, dtype=torch.float32
    )
    t_scalar = model._time_reparam.tau_to_t(tau_tensor)
    t_mapped = float(t_scalar[0].item())
    t_full = t_scalar[:, None].expand(-1, input_ids.shape[1])

    if force_full_active:
        with force_full_active_revelation(model):
            denoiser_inputs = model._prepare_inputs(
                input_ids=input_ids,
                attention_mask=attention_mask,
                context_mask=context_mask,
                t=t_full,
            )
    else:
        denoiser_inputs = model._prepare_inputs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            context_mask=context_mask,
            t=t_full,
        )

    valid_mask = denoiser_inputs.tokens_mask.bool()
    channel_p = channel_posterior(denoiser_inputs.continuous_states, denoiser_inputs.t)
    channel_diag = _diagnostics_from_posterior(
        channel_p, denoiser_inputs.x0, valid_mask, tau=tau, t=t_mapped
    )

    model_diag = None
    if not skip_model_posterior:
        with torch.no_grad():
            backbone_output = model._backbone_forward(denoiser_inputs)
            # Matches base.py Denoiser.forward's own extraction (training call
            # site, P0 audit item 3): unwrap `.logits` before `_forward`'s
            # log_softmax, which only accepts a plain tensor.
            backbone_logits = getattr(backbone_output, "logits", backbone_output)
            log_p_model = model._forward(backbone_logits, denoiser_inputs)
            model_p = log_p_model.exp()
        model_diag = _diagnostics_from_posterior(
            model_p, denoiser_inputs.x0, valid_mask, tau=tau, t=t_mapped
        )

    return ChannelVsModelResult(
        tau=tau, t_mapped=t_mapped, channel=channel_diag, model=model_diag
    )
