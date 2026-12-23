"""SetFlow (BlockFlow P9): recovers the SW-SetDLM singleton conditional
training mechanism (Set Diffusion, Arriola & Kuleshov, arXiv:2607.01775,
Secs 3-5/Eq. 9), adapted to this repo's Gaussian-to-one-hot continuous flow
(AdaptiveBlockFlow's VFM, see `src.denoiser.blockflow`), on packed LM1B with
FLM's decoding-error time reparameterization (arXiv:2602.16813, Sec 4.1/
Eq. 22) as the network time conditioning. See
`docs/blockflow_p9_setflow_packed_lm1b_results.md` for the full contract.

This is a combined improved recipe (new data convention + new conditional
training + FLM-compatible network time), not an isolated causal ablation
against the existing `AdaptiveBlockFlow` checkpoints -- those are left
completely untouched by this module.

Only the unconditional packed-LM1B case is supported: exactly `config.length`
valid positions per row, position 0 fixed as BOS/context. Fails loudly
(assert, not silent masking) on anything else.
"""
import math
from typing import Any, Optional

import torch
from transformers import PreTrainedTokenizer
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from src.denoiser.base import (
    Denoiser,
    DenoiserConfig,
    DenoiserInput,
    LossAndNllOutput,
)
from src.denoiser.setflow_order import (
    build_dual_copy_keep_mask,
    build_generation_keep_mask,
    make_setflow_order_schedule,
    plan_ranked_first_hitting_grid,
    sample_singleton_order,
)
from src.denoiser.time_reparam import TimeReparam


class SetFlowConfig(DenoiserConfig):
    """Config for SetFlow (Sec 8.1's `configs/model/setflow.yaml` contract)."""

    def __init__(
        self,
        length: int = 128,
        keep_clean_bos: bool = True,
        ordering_horizon: int = 128,
        desired_window: int = 4,
        max_window: int = 8,
        order_grid_steps: int = 128,
        training_set_size: int = 1,
        flow_time_schedule: str = "flm_decoding_error",
        flow_time_conditioning: str = "tau",
        planner: str = "ranked_first_hitting_grid",
        num_flow_steps: int = 16,
        # Reserved for config-schema parity with AdaptiveBlockFlowConfig;
        # SetFlow's loss/generation paths have no Gaussian-evidence-residual
        # mechanism (Sec 4/6 describe none), so this is stored but never
        # read -- NOT a silent no-op flag masking real behavior, just an
        # unused field kept so the same launcher override vocabulary works.
        gaussian_logit_residual: bool = False,
        **kwargs: Any,
    ):
        super().__init__(length=length, **kwargs)
        if ordering_horizon != length:
            raise ValueError(
                f"ordering_horizon ({ordering_horizon}) must equal length ({length}): "
                "the order schedule spans the whole canvas, not a sub-window."
            )
        if flow_time_schedule != "flm_decoding_error":
            raise ValueError(
                f"Only flow_time_schedule='flm_decoding_error' is implemented, "
                f"got {flow_time_schedule!r}."
            )
        if flow_time_conditioning != "tau":
            raise ValueError(
                f"Only flow_time_conditioning='tau' is implemented, got "
                f"{flow_time_conditioning!r}."
            )
        if planner != "ranked_first_hitting_grid":
            raise ValueError(
                f"Only planner='ranked_first_hitting_grid' (with 'singleton_replay' "
                f"available at generate()-call time for sanity checks) is implemented, "
                f"got {planner!r}."
            )
        self.keep_clean_bos = keep_clean_bos
        self.ordering_horizon = ordering_horizon
        self.desired_window = desired_window
        self.max_window = max_window
        self.order_grid_steps = order_grid_steps
        self.training_set_size = training_set_size
        self.flow_time_schedule = flow_time_schedule
        self.flow_time_conditioning = flow_time_conditioning
        self.planner = planner
        self.num_flow_steps = num_flow_steps
        self.gaussian_logit_residual = gaussian_logit_residual
        # `DenoiserConfig.__init__` (just ran via `super().__init__` above)
        # always lets `tokenization_config` clobber these two fields when
        # present -- and BERT-family tokenizers (e.g. bert-base-uncased)
        # have no true BOS/EOS token, so the repo's generic
        # `_make_tokenization_config`/`maybe_add_missing_special_tokens`
        # fallback aliases BOTH `bos_token_id` and `eos_token_id` to SEP,
        # losing the genuine CLS-vs-SEP distinction those tokenizers
        # actually have. SetFlow's packed-data contract (Sec 3) requires a
        # fixed start token distinct from the inter-sentence delimiter --
        # when the tokenizer genuinely has that distinction (CLS/SEP), pin
        # bos/eos to it explicitly rather than trusting the lossy generic
        # fallback. Tokenizers with a NATIVE bos/eos pair (e.g. GPT-2,
        # where bos_token_id == eos_token_id == 50256 is the tokenizer's
        # own real convention, not a fallback artifact) are left exactly
        # as the generic resolution set them -- SetFlow never reads
        # `self.eos_token_id` for anything functional (only `bos_token_id`,
        # to fix the canvas's first position), so bos==eos is safe.
        cls_id = (self.tokenization_config or {}).get("cls_token_id")
        sep_id = (self.tokenization_config or {}).get("sep_token_id")
        if cls_id is not None and sep_id is not None:
            self.bos_token_id = cls_id
            self.eos_token_id = sep_id


# P12a diagnostic grids (docs/euler_grid_regression_diagnostic.md): a 2x2
# factorial crossing of the early (t in [0, 0.875]) and late (t in
# [0.875, 1]) portions of the existing 16-step ("A") and 32-step ("B")
# uniform-physical-time grids, isolating which region drives the 32-step
# regression documented in docs/larger_steps_worst.md. Endpoint 1.0 is
# included in every grid but -- exactly as for "flm_decoding_error"/
# "uniform_physical" -- is never itself used as a network_time query (the
# solver loop below returns `q` on its last iteration before reaching it).
_P12A_GRID_A = [i / 16 for i in range(17)]
_P12A_GRID_B = [i / 32 for i in range(33)]
_P12A_LATE_EXTRA = (29 / 32, 31 / 32)
_P12A_GRID_C = sorted(set(_P12A_GRID_A) | set(_P12A_LATE_EXTRA))  # early=A, late=B
_P12A_GRID_D = sorted(set(_P12A_GRID_B) - set(_P12A_LATE_EXTRA))  # early=B, late=A
assert len(_P12A_GRID_C) == 19 and len(_P12A_GRID_D) == 31


def _build_time_grid(
    time_reparam: TimeReparam,
    time_schedule: str,
    num_flow_steps: int,
    device: torch.device,
    mix_alpha: Optional[float] = None,
) -> tuple[torch.FloatTensor, torch.FloatTensor]:
    """Returns `(t_grid, u_grid)`, each of length `effective_num_flow_steps +
    1` where `effective_num_flow_steps = len(t_grid) - 1` -- callers must
    derive the step count FROM the returned grid, not assume it equals the
    requested `num_flow_steps`: the two P12a diagnostic schedules below are
    fixed-shape (18 and 30 steps respectively) regardless of what was
    requested, exactly mirroring "uniform_physical"'s own
    `t_to_tau`-conditioning convention but with a non-equally-spaced
    physical grid.

    For EVERY schedule, `u_grid` (the actual `network_time` conditioning
    fed to the model) is always `time_reparam.t_to_tau(t_grid)` -- the
    ORIGINAL, unmixed tau(t) -- never `tau_alpha(t)` or `n/N`. Only the
    PLACEMENT of the physical grid points differs between schedules; the
    network always sees the true task-difficulty for wherever it actually
    is.
    """
    if time_schedule == "flm_decoding_error":
        u_grid = torch.linspace(0, 1, num_flow_steps + 1, device=device, dtype=torch.float32)
        t_grid = time_reparam.tau_to_t(u_grid).float()
    elif time_schedule == "uniform_physical":
        t_grid = torch.linspace(0, 1, num_flow_steps + 1, device=device, dtype=torch.float32)
        u_grid = time_reparam.t_to_tau(t_grid).float()
    elif time_schedule in ("early16_late32", "early32_late16"):
        values = _P12A_GRID_C if time_schedule == "early16_late32" else _P12A_GRID_D
        t_grid = torch.tensor(values, device=device, dtype=torch.float32)
        u_grid = time_reparam.t_to_tau(t_grid).float()
    elif time_schedule == "mixed_physical_flm":
        if mix_alpha is None:
            raise ValueError("time_schedule='mixed_physical_flm' requires mix_alpha.")
        if not (0.0 <= mix_alpha <= 1.0):
            raise ValueError(f"mix_alpha must lie in [0, 1], got {mix_alpha!r}.")
        if mix_alpha == 0.0:
            # Recurse into the exact existing branch -- bitwise parity with
            # "uniform_physical", not just numerically close (a round-trip
            # through t_to_tau/tau_to_t would otherwise perturb u_grid in
            # the last few ULPs relative to the branch's own computation).
            return _build_time_grid(time_reparam, "uniform_physical", num_flow_steps, device)
        elif mix_alpha == 1.0:
            return _build_time_grid(time_reparam, "flm_decoding_error", num_flow_steps, device)
        t_grid = time_reparam.build_mixed_grid(mix_alpha, num_flow_steps).to(device)
        u_grid = time_reparam.t_to_tau(t_grid).float()
    else:
        raise ValueError(f"Unknown time_schedule {time_schedule!r}.")
    t_grid[0] = 0.0
    t_grid[-1] = 1.0
    return t_grid, u_grid


class SetFlow(Denoiser):
    """Dense dual-copy singleton-conditional continuous-flow denoiser.

    Training (Sec 4.3): for every packed row, draws one data-independent
    singleton reveal order (`sample_singleton_order`, reusing
    `StaggeredNoise`), builds a clean copy (BOS + targets in reveal order)
    and a noisy copy (Gaussian-to-one-hot interpolant at each target's own
    independently-sampled FLM progress), runs ONE backbone forward over the
    concatenated (2L-1)-length dual-copy sequence under the static
    rank-coordinate keep mask (`build_dual_copy_keep_mask`), and scores dense
    cross-entropy over all L-1 noisy queries (no window truncation, no
    clean-copy loss).

    Generation (Sec 6.2/6.3): a single ranked-first-hitting-grid replay --
    the SAME order distribution as training, batched into candidate windows
    of up to `max_window` positions sharing a forward-reveal-time bin, each
    window resolved by 16 uncached Euler evaluations
    (`_solve_candidates`/Sec 6.3) conditioned on all previously accepted
    tokens. `planner="singleton_replay"` (accept exactly one rank per round)
    is also available for sequential-correctness sanity checks only -- not
    the primary 150-sample benchmark mode.
    """

    config_class = SetFlowConfig

    def __init__(
        self,
        config: SetFlowConfig,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        **kwargs: Any,
    ):
        super().__init__(config, tokenizer, **kwargs)
        if self.bos_token_id is None or self.eos_token_id is None:
            raise ValueError(
                "SetFlow requires both bos_token_id and eos_token_id to be set "
                "(the packed-data BOS/SEP contract, Sec 3)."
            )
        self.length = config.length
        self.desired_window = config.desired_window
        self.max_window = config.max_window
        self.order_grid_steps = config.order_grid_steps
        self.num_flow_steps = config.num_flow_steps
        self.order_schedule = make_setflow_order_schedule(
            length=self.length,
            desired_window=self.desired_window,
            max_window=self.max_window,
        )
        self._time_reparam = TimeReparam(vocab_size=self.vocab_size)
        self._keep_mask_cache: dict[tuple, torch.BoolTensor] = {}

    def _dual_copy_keep_mask(self, device: torch.device) -> torch.BoolTensor:
        key = (self.length, device)
        if key not in self._keep_mask_cache:
            self._keep_mask_cache[key] = build_dual_copy_keep_mask(
                self.length, device=device
            )
        return self._keep_mask_cache[key]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def _prepare_inputs(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
        context_mask: Optional[torch.FloatTensor] = None,
        t: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[Cache] = None,
    ) -> DenoiserInput:
        del t, past_key_values, context_mask  # unconditional-only; see class docstring
        device = input_ids.device
        batch_size, length = input_ids.shape
        if length != self.length:
            raise ValueError(
                f"SetFlow requires canvas length {self.length}, got {length}."
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if not (attention_mask == 1).all():
            raise ValueError(
                "SetFlow's first implementation supports only fully-valid packed "
                "rows (every position attention_mask=1) -- got a padded/partial "
                "row. Build/verify the canonical packed cache (Sec 3) instead of "
                "silently masking here."
            )
        if not (input_ids[:, 0] == self.bos_token_id).all():
            raise ValueError(
                f"SetFlow requires input_ids[:, 0] == bos_token_id "
                f"({self.bos_token_id}) on every row (packed-data contract, Sec 3)."
            )

        num_targets = length - 1
        perm, _T = sample_singleton_order(
            batch_size, length, self.order_schedule, device
        )
        clean_ids = torch.gather(input_ids, dim=-1, index=perm)  # (B, L)
        labels = clean_ids[:, 1:]  # (B, M)

        tau = torch.rand(batch_size, num_targets, device=device, dtype=torch.float32)
        t_phys = self._time_reparam.tau_to_t(tau).float()  # (B, M)

        z = torch.randn(
            batch_size, num_targets, self.vocab_size, device=device, dtype=torch.float32
        )
        z.mul_(1.0 - t_phys[..., None])
        z.scatter_add_(-1, labels[..., None], t_phys[..., None])

        clean_h = self.backbone.vocab_embed(clean_ids)  # (B, L, d)
        noisy_h = z @ self.backbone.vocab_embed.embedding  # (B, M, d)
        inputs_embeds = torch.cat([clean_h, noisy_h], dim=1)  # (B, 2L-1, d)

        position_ids = torch.cat([perm, perm[:, 1:]], dim=1)  # (B, 2L-1)
        network_time = torch.cat(
            [
                torch.ones(batch_size, length, device=device, dtype=torch.float32),
                tau,
            ],
            dim=1,
        )  # (B, 2L-1): clean=1.0, noisy=tau

        keep = self._dual_copy_keep_mask(device)
        attn_mask_float = self._preprocess_attention_mask(
            keep[None, None, :, :], dtype=torch.float32
        )
        tokens_mask = torch.ones(
            batch_size, num_targets, device=device, dtype=torch.float32
        )

        return DenoiserInput(
            xt=clean_ids,
            x0=labels,
            attention_mask=attn_mask_float,
            tokens_mask=tokens_mask,
            t=t_phys,
            backbone_kwargs={
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "network_time": network_time,
                "perm": perm,
            },
        )

    def _backbone_forward(
        self,
        denoiser_inputs: DenoiserInput,
        **_unused_kwargs: Any,
    ) -> CausalLMOutputWithPast:
        bk = denoiser_inputs.backbone_kwargs
        h, cond = self.backbone.run_mixed_hidden(
            inputs_embeds=bk["inputs_embeds"],
            position_ids=bk["position_ids"],
            network_time=bk["network_time"],
            attention_mask=denoiser_inputs.attention_mask,
        )
        logits = self.backbone.output_layer(h[:, self.length :], cond[:, self.length :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=None)

    def _compute_loss(
        self,
        model_output: torch.FloatTensor,
        denoiser_inputs: DenoiserInput,
        **kwargs: Any,
    ) -> LossAndNllOutput:
        del kwargs
        labels = denoiser_inputs.x0  # (B, M)
        log_p_theta = torch.gather(
            model_output, dim=-1, index=labels[..., None]
        ).squeeze(-1)
        nlls = -log_p_theta * denoiser_inputs.tokens_mask
        count = denoiser_inputs.tokens_mask.sum(dim=-1).clamp_min(1)
        token_nll = (nlls.sum(dim=-1) / count).mean()
        return LossAndNllOutput(loss=token_nll, nlls=nlls, other_loss_terms={})

    # ------------------------------------------------------------------
    # Generation (Sec 6.2/6.3)
    # ------------------------------------------------------------------
    def _solve_candidates(
        self,
        clean_ids: torch.LongTensor,
        clean_positions: torch.LongTensor,
        candidate_positions: torch.LongTensor,
        num_flow_steps: int,
        time_schedule: str = "flm_decoding_error",
        mix_alpha: Optional[float] = None,
        confidence_probe_calls: Optional[set] = None,
        confidence_probe_sink: Optional[list] = None,
    ) -> torch.FloatTensor:
        """Sec 6.3: resolves one candidate window conditioned on `clean_ids`
        (already-accepted tokens, in reveal order) via `num_flow_steps`
        uncached Euler evaluations. Returns the final softmax distribution
        `q`, shape (1, K, V) -- caller takes argmax and commits.

        `time_schedule`:
          - "flm_decoding_error" (default, unchanged): Euler steps are placed
            uniformly in tau (task difficulty) and mapped through the FLM
            reparam to physical time `t`; the network is conditioned on
            `u_grid[n]` (= tau), exactly matching training.
          - "uniform_physical": inference-time-only ablation. Euler steps are
            placed uniformly in raw physical time `t` instead (the pre-FLM
            convention, which spends most steps in the low-signal region near
            t=0 -- see `time_reparam.py`'s docstring). The network is still
            conditioned on the CORRECT tau for whatever physical t each step
            actually sits at (via `TimeReparam.t_to_tau`), so only the
            step-placement grid changes, not the conditioning semantics the
            model was trained under. No training/model change either way.
          - "early16_late32" / "early32_late16": P12a diagnostic grids (see
            `docs/euler_grid_regression_diagnostic.md`) -- fixed-shape 2x2
            factorial crosses of the early/late portions of the 16- and
            32-step uniform-physical grids, overriding `num_flow_steps` to
            18/30 respectively regardless of the value passed in.
          - "mixed_physical_flm" (P12, requires `mix_alpha` in [0,1]): Euler
            steps are placed uniformly in `tau_alpha(t) = (1-mix_alpha)*t +
            mix_alpha*alpha(t,V)` space (see `TimeReparam.build_mixed_grid`),
            a convex combination of the "uniform_physical" (alpha=0) and
            "flm_decoding_error" (alpha=1) step-PLACEMENT principles. The
            network conditioning is, as always, the ORIGINAL (unmixed)
            `t_to_tau(t)` -- `mix_alpha` only ever changes where the physical
            grid points sit, never what the model is told once it's queried.

        `confidence_probe_calls`/`confidence_probe_sink` (P14d section 5,
        default `None` -- a no-op, byte-identical to every existing caller):
        when `confidence_probe_calls` is given, at each 1-indexed solver
        call `n+1` in that set, appends one dict of PER-CANDIDATE scalar
        diagnostics (`top1_prob`, `normalized_entropy`, `margin`, `top1_id`,
        `call_idx`) derived from the already-computed `q` to
        `confidence_probe_sink`, with NO extra network calls and NO full
        `(1, K, V)` tensor ever stored. Purely additive: does not touch `z`
        or the returned `q`, so disabled vs. enabled produce identical
        terminal output for the same RNG state (see
        `tests/test_p14d_instrumentation.py`).
        """
        device = clean_ids.device
        num_clean = clean_ids.shape[-1]
        num_candidates = candidate_positions.shape[-1]
        vocab_size = self.vocab_size

        t_grid, u_grid = _build_time_grid(
            self._time_reparam, time_schedule, num_flow_steps, device, mix_alpha=mix_alpha
        )
        num_flow_steps = len(t_grid) - 1
        z = torch.randn(1, num_candidates, vocab_size, device=device, dtype=torch.float32)

        keep = build_generation_keep_mask(num_clean, num_candidates, device=device)
        attn_mask_float = self._preprocess_attention_mask(
            keep[None, None, :, :], dtype=torch.float32
        )
        position_ids = torch.cat([clean_positions, candidate_positions], dim=-1)
        clean_h = self.backbone.vocab_embed(clean_ids)  # (1, C, d)

        q = None
        for n in range(num_flow_steps):
            noisy_h = z @ self.backbone.vocab_embed.embedding  # (1, K, d)
            inputs_embeds = torch.cat([clean_h, noisy_h], dim=1)
            network_time = torch.cat(
                [
                    torch.ones(1, num_clean, device=device, dtype=torch.float32),
                    torch.full(
                        (1, num_candidates),
                        float(u_grid[n]),
                        device=device,
                        dtype=torch.float32,
                    ),
                ],
                dim=1,
            )
            h, cond = self.backbone.run_mixed_hidden(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                network_time=network_time,
                attention_mask=attn_mask_float,
            )
            logits = self.backbone.output_layer(h[:, num_clean:], cond[:, num_clean:])
            q = logits.float().softmax(-1)
            call_idx = n + 1
            if confidence_probe_calls is not None and call_idx in confidence_probe_calls:
                top2 = torch.topk(q, k=2, dim=-1)
                top1_prob = top2.values[..., 0]
                margin = top2.values[..., 0] - top2.values[..., 1]
                top1_id = top2.indices[..., 0]
                entropy_nats = -(q * (q.clamp_min(1e-12)).log()).sum(dim=-1)
                normalized_entropy = entropy_nats / math.log(vocab_size)
                confidence_probe_sink.append({
                    "call_idx": call_idx,
                    "top1_prob": top1_prob.detach().cpu().squeeze(0),
                    "normalized_entropy": normalized_entropy.detach().cpu().squeeze(0),
                    "margin": margin.detach().cpu().squeeze(0),
                    "top1_id": top1_id.detach().cpu().squeeze(0),
                })
            if n == num_flow_steps - 1:
                return q
            t0, t1 = t_grid[n], t_grid[n + 1]
            assert t0 < 1 and t1 >= t0, (
                f"non-monotonic/boundary physical-time step at n={n}: "
                f"t0={float(t0)}, t1={float(t1)}"
            )
            z = z + (t1 - t0) * (q - z) / (1 - t0)
        return q

    @torch.inference_mode()
    def generate(
        self,
        inputs: Optional[torch.LongTensor] = None,
        batch_size: int = 1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        base_seed: Optional[int] = None,
        schedule_seed: Optional[int] = None,
        planner: str = "ranked_first_hitting_grid",
        num_flow_steps: Optional[int] = None,
        time_schedule: str = "flm_decoding_error",
        mix_alpha: Optional[float] = None,
        return_dict_in_generate: bool = False,
        **kwargs: Any,
    ):
        del inputs, kwargs  # unconditional only; inputs is always just [BOS]
        if batch_size != 1:
            raise ValueError("SetFlow generation currently supports batch_size=1 only.")
        if planner not in ("ranked_first_hitting_grid", "singleton_replay"):
            raise ValueError(f"Unknown planner {planner!r}.")
        num_flow_steps = num_flow_steps or self.num_flow_steps
        length = self.length
        device_t = torch.device(device)
        # Resolve the EFFECTIVE step count once (the P12a diagnostic grids
        # are fixed-shape and override whatever was requested) so NFE
        # accounting below always matches what `_solve_candidates` actually
        # runs per round -- deterministic, so recomputing it again inside
        # `_solve_candidates` for each candidate group is harmless.
        _probe_t_grid, _ = _build_time_grid(
            self._time_reparam, time_schedule, num_flow_steps, device_t, mix_alpha=mix_alpha
        )
        num_flow_steps = len(_probe_t_grid) - 1

        canvas = torch.empty(length, dtype=torch.long, device=device_t)
        known = torch.zeros(length, dtype=torch.bool, device=device_t)
        canvas[0] = self.bos_token_id
        known[0] = True
        reveal_order: list[int] = [0]

        # Schedule RNG kept strictly separate from candidate (Gaussian prior)
        # RNG, per Sec 6.2 -- both go through the global torch RNG (the
        # underlying `StaggeredNoise.compute_first_hitting_times` takes no
        # generator argument), so the separation is enforced by re-seeding
        # immediately before each phase rather than threading generators.
        if schedule_seed is not None:
            torch.manual_seed(schedule_seed)
        T = self.order_schedule.compute_first_hitting_times(
            batch_size=1, length=length, device=device_t, dtype=torch.float64
        )[0]
        ranked_target_positions = sorted(
            range(1, length), key=lambda i: (-float(T[i]), i)
        )
        if planner == "singleton_replay":
            groups = [[p] for p in ranked_target_positions]
        else:
            r = 1.0 - T
            bin_id = (self.order_grid_steps * r).floor().long().clamp(
                0, self.order_grid_steps - 1
            )
            groups = plan_ranked_first_hitting_grid(
                ranked_target_positions, bin_id, self.max_window
            )

        if base_seed is not None:
            torch.manual_seed(base_seed)

        nfe = 0
        for candidate_positions in groups:
            clean_ids = canvas[reveal_order].unsqueeze(0)
            clean_positions_t = torch.tensor(
                reveal_order, device=device_t, dtype=torch.long
            ).unsqueeze(0)
            candidate_positions_t = torch.tensor(
                candidate_positions, device=device_t, dtype=torch.long
            ).unsqueeze(0)
            q = self._solve_candidates(
                clean_ids,
                clean_positions_t,
                candidate_positions_t,
                num_flow_steps,
                time_schedule=time_schedule,
                mix_alpha=mix_alpha,
            )
            ids = q.argmax(-1).squeeze(0)
            idx_tensor = candidate_positions_t[0]
            assert not known[idx_tensor].any(), "candidate position committed twice"
            canvas[idx_tensor] = ids
            known[idx_tensor] = True
            reveal_order.extend(candidate_positions)
            nfe += num_flow_steps

        assert known.all(), "generation finished with unresolved positions"
        assert len(reveal_order) == len(set(reveal_order)) == length, (
            "reveal order must cover every position exactly once"
        )

        sequences = canvas.unsqueeze(0)
        if return_dict_in_generate:
            from src.denoiser.blockflow import BlockFlowGenerationOutput

            return BlockFlowGenerationOutput(
                sequences=sequences, nfe=nfe, num_rounds=len(groups)
            )
        return sequences
