# BlockFlow incremental KV-cache: design notes (not implemented)

Status: planning only. No code written. This captures what's needed to safely
add KV-caching to `AdaptiveBlockFlow`/`AdaptiveBlockFlowEmbed` generation,
per `docs/mypapers/main.tex` Section 6.2 ("Safe incremental KV-cache
construction"), milestone M3 (explicitly deferred — M1/M2 only are done).

## What caching actually speeds up (and what it doesn't)

- **Training: no benefit.** One training step = one randomly-sampled
  revelation round, one noisy interpolant, one forward pass
  (`AdaptiveBlockFlow._prepare_inputs` + one `_backbone_forward` call). There
  is no sequential/iterative reuse within a step to cache across.
- **Generation: real benefit, same NFE, less FLOPs/wall-clock per
  evaluation.** Two redundant-computation sources today, both in
  `_solve_flow_round` (`src/denoiser/blockflow.py:448-544`):
  1. Across **rounds**: each new round re-derives clean-position hidden
     states for the *entire* growing committed prefix from scratch, even
     though committed tokens never change (`generate`'s round loop, lines
     546-629).
  2. Across **Euler steps within a round**: the inner loop (lines 421-449)
     calls `_backbone_forward` once per `num_flow_steps` (16 by default),
     and every call re-encodes the same clean/committed prefix, which is
     time-invariant (only the active positions' `continuous_states` and `t`
     change step to step).

Caching removes both: precompute clean-prefix KV once per round (or once
per newly-committed group), reuse across all 16 Euler steps and across
rounds for positions that stay committed.

## Why this is unsafe to do naively (the spec's actual warning)

Section 6.2 of the spec, and `_build_attention_mask`
(`blockflow.py:362-410`), both depend on **clean/committed representations
being independent of the current flow time `t`**. Concretely:
`t_cond_input` (`blockflow.py:429-431`) sets clean/committed positions'
AdaLN conditioning to a fixed `t=1`, not the active block's `t` — this is
already a precondition for caching to be sound (if committed positions'
hidden states depended on the active block's `t`, a cached KV would go
stale every Euler step and caching would silently corrupt outputs). Any
cache implementation must preserve this invariant exactly; if a future
change makes clean positions' conditioning depend on round-local `t`,
caching must be disabled or this needs re-deriving.

The spec's four correctness requirements (`main.tex` Section 6.2),
restated against this codebase:

1. **Precompute clean-prefix KV with source-only / clean-only attention** —
   i.e. run the clean portion of `_build_attention_mask` in isolation
   (`clean_q & clean_k & causal_among_clean`, `blockflow.py:410`) once, cache
   the resulting per-layer K/V.
2. **Each flow Euler step attends to the cached clean KV + full active-to-
   active (per `active_attention` mode)** — never append the *changing*
   noisy active states (`continuous_states`/`z`) to any persistent cache;
   they're redrawn every round (`z = torch.randn(...)`,
   `blockflow.py:505`) and recomputed every Euler step.
3. **After committing `S_k`** (`generate`'s `commit_positions`,
   `blockflow.py:607-611`), do a **separate clean-context-only forward**
   for the newly-committed group (now discrete token IDs, `t=1`, no active
   neighbors) and append its KV to the persistent cache — do not reuse the
   last Euler step's noisy-conditioned hidden states for these positions,
   since those were computed under a different (noisy, round-local `t`)
   regime.
4. **Maintain absolute position + reveal-group metadata.** Under the
   current fixed left-to-right commitment schedule this is simple (commit
   order == position order), but the spec explicitly calls out that a
   future Stage-2 controller may commit out of order — cache bookkeeping
   must key by absolute position, not append order, from the start.
5. **Parity gate before enabling by default**: cached and uncached
   `_solve_flow_round` must produce numerically identical `p_theta`/logits
   given the same sampled noise, committed set, mask, and timesteps. This
   needs a dedicated test (analogous to the existing
   `test_blockflow_attention_contract.py` real-backbone perturbation
   tests), run before any cached code path is trusted.

## Reusable prior art already in this repo

- `src/denoiser/base.py`'s `Denoiser` already declares the two hook methods
  a caching implementation is expected to fill in:
  `_prepare_inputs_inference` (raises `NotImplementedError` by default,
  `base.py:210-221`) and `update_cache` (`base.py:447-471`, a working
  generic driver that calls `_prepare_inputs_inference(..., return_updated_cache=True)`
  then strips `logits` before storing). `AdaptiveBlockFlow` does not
  override either — `generate`/`_solve_flow_round` always do full,
  uncached forward passes.
- `src/denoiser/setdlm.py`'s `SetDLM` **already implements real incremental
  KV-caching** (`update_cache`/`_prepare_inputs_inference`, roughly
  lines 424-667 per this session's research pass), including
  first-hitting-time-based cache promotion for its permuted/set-causal
  ordering. This is the closest existing, working reference for the
  plumbing (how `past_key_values`/`DynamicCache` gets threaded through
  `AutoModelFromPreTrained`/backbone `forward`, how a cache gets truncated/
  extended) — it solves a harder problem (arbitrary permutation order) than
  BlockFlow's fixed left-to-right schedule needs, so adapting it means
  simplifying, not architecturally copying.
- `src/backbone/automodel.py`'s `AutoModelFromPreTrained.forward` already
  has a `fix_cache_length`/`past_key_values: DynamicCache` parameter and
  cache-truncation logic (lines 94-131) — built for AR-style backbones, not
  yet wired to `ContinuousDIT`/`AdaptiveBlockFlow`.

## Suggested implementation order (when picked up)

1. Write the parity test harness *first* (uncached vs. a hand-rolled
   two-pass "precompute clean KV, reuse it" reference, on the existing
   tiny deterministic backbone fixtures) — defines "correct" before any
   real caching code exists.
2. Implement `AdaptiveBlockFlow._prepare_inputs_inference` /
   `update_cache`, modeled on `SetDLM`'s but simplified for the fixed
   left-to-right schedule (no permutation/first-hitting-time logic needed).
3. Thread `past_key_values` through `_solve_flow_round`'s Euler loop so
   only the active span's hidden states are recomputed per step, clean KV
   is read from cache.
4. Re-run the parity test; only switch `generate`'s default to the cached
   path once it passes bit-for-bit (or documented-tolerance) parity.
5. Re-measure NFE *and* wall-clock/FLOPs before/after on a real checkpoint
   (same discipline as the `flow_scope` before/after comparison already in
   `docs/blockflow_old_code_root_cause_audit.md`) — report both, since NFE
   count doesn't change, only cost-per-evaluation does.

Out of scope for this note: Stage 2 (`rollout_for_grpo`)'s caching
requirements (policy may commit out of order — item 4 above already flags
this) and the T5-embed variant (separate backbone, separate conditioning
mechanism, not covered here).
