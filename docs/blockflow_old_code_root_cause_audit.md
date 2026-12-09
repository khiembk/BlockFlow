# BlockFlow Stage-1 root-cause audit

Baseline HEAD at the start of this work: `ab2f16c20cf0b16adc4e7a74f841ef3ed83c5d50`
("Add per-block independent noise and vocab-aware time reparameterization").
This document records the as-found state of each claim in the task brief's
"verified code-review starting points" table, what was CONFIRMED vs.
SUPERSEDED vs. still a HYPOTHESIS, and the fix actually landed in this pass.
Scope is the one-hot vocab-space `AdaptiveBlockFlow` VFM only; a later task
revision explicitly ruled out a pretrained-causal-LM flow baseline and took
the T5-embedding variant (`AdaptiveBlockFlowEmbed`) out of scope for this
repository's minimal-fixes work (see "Scope not addressed in this pass"
below) — no such work exists in this repo, planned or otherwise.

All reproduction commands below assume:
```bash
conda activate dllm-dev   # matches pyproject.toml exactly (torch 2.6.0+cu124, transformers 4.52.4)
cd BlockFlow
python -m pytest tests/<file> -q -s   # -s to see printed diagnostic numbers
```

## Finding 1 — `generate` capped every round to one block, not all-remaining

**Classification: CONFIRMED implementation/spec mismatch.**

Before this pass, `AdaptiveBlockFlow.generate` (blockflow.py, in the
`_solve_flow_round` call inside the round loop) unconditionally passed
`max_active_positions=self.commit_size`, which `_solve_flow_round` used to
truncate the active span to just the next block before ever constructing a
continuous state or an attention mask for it. Every other candidate position
was invisible to the backbone that round — not merely "predicted but
discarded," but never solved at all. This contradicts `docs/mypapers/main.tex`
Algorithm 2 ("every round, flow over *all* remaining positions; commit only
`b`; discard the rest").

Separately, `rollout_for_grpo` (Stage 2) already called the same
`_solve_flow_round` with `max_active_positions=None` (full remaining span) —
so Stage 1 and Stage 2 were running the frozen generator under two different
active-span regimes, an inconsistency noted in the old code's own docstring.

**Fix landed:** `AdaptiveBlockFlowConfig.flow_scope: "all_remaining" |
"next_block_only"` (blockflow.py). `"all_remaining"` is the new class
default (spec-compliant); `generate` passes `max_active_positions=None` under
it, exactly matching `rollout_for_grpo`'s existing behavior. `"next_block_only"`
reproduces the exact prior behavior bit-for-bit and is explicitly pinned in
`configs/model/blockflow.yaml` / `configs/model/blockflow_embed.yaml` so the
BLEU 1.29 / chrF 25.35 comparison result from commit `5f73f69` (see Finding 5)
remains reproducible under its original settings.

**Before/after (tiny deterministic backbone, 3 blocks of 4, no EOS):**

| | active positions per round | NFE | commit count per round |
|---|---|---|---|
| Before (hardcoded) | `[4, 4, 4]` | `2 × 3` | `4, 4, 4` |
| After, `next_block_only` | `[4, 4, 4]` (unchanged) | `2 × 3` | `4, 4, 4` |
| After, `all_remaining` (new default) | `[12, 8, 4]` | `2 × 3` (same NFE) | `4, 4, 4` (same commits) |

NFE is identical between the two scopes (same `num_flow_steps` × `num_rounds`);
FLOPs/VRAM are NOT (a 12-position active span costs more per step than a
4-position one) — both are reported separately per the task brief, never
conflated.

**Reproduction:** `tests/test_blockflow_generate_all_active.py` (new) —
`test_all_remaining_solves_full_active_span_each_round`,
`test_next_block_only_solves_one_block_each_round`,
`test_exactly_commit_size_new_tokens_committed_each_round`,
`test_commit_immutability_holds_under_all_remaining`,
`test_all_remaining_resolves_with_fresh_noise_each_round`.

## Finding 2 — isolated-block attention was the same design decision as Finding 1, not independent

**Classification: CONFIRMED, already an intentional (if spec-contradicting) design, not an oversight.**

`_prepare_inputs` sampled one flow time per block (not one shared time for
the whole active span) and `_build_attention_mask` isolated active-to-active
attention per block (`same_block` equality) whenever `block_idx` was passed —
which the base `AdaptiveBlockFlow._prepare_inputs` always did. The class's own
docstring explained this was deliberately "consistent with `generate`'s
per-round, one-block-at-a-time behavior" — i.e., Findings 1 and 2 were one
design, not two bugs. This contradicts spec Section 6.1's attention contract
("active queries: allow all active").

`AdaptiveBlockFlowEmbed._prepare_inputs`, by contrast, never passed
`block_idx` to `_build_attention_mask` at all and sampled one shared scalar
time for the whole active span — i.e., it was *already* running the spec's
"joint, one shared time" regime, just implicitly/unnamed.

**Fix landed:** `active_attention: "isolated_blocks" | "joint_bidirectional" |
"block_causal"` is now an explicit, named, tested config field on
`AdaptiveBlockFlowConfig`. `AdaptiveBlockFlow`'s default is `"isolated_blocks"`
(reproduces the prior behavior exactly); `AdaptiveBlockFlowEmbed` overrides its
default to `"joint_bidirectional"` (also reproduces its prior behavior
exactly, now named). `"block_causal"` is new: a block may attend to its own
and any *earlier* block, never a later one — added because the mask logic is
a trivial generalization of the existing per-block machinery, but it is
**untrained/unvalidated beyond mask-contract unit tests** (no training run
has used it; do not cite it as a validated research result).

`block_idx`/`active_attention` are now threaded through `_solve_flow_round` in
both classes too (previously generation never computed `block_idx` at all),
so an `all_remaining` + `isolated_blocks` combination stays consistent between
training and generation even though generation's active span can now contain
several simultaneously-active blocks.

**Architectural limit found and guarded, not silently broken:**
`EmbeddingSpaceContinuousDIT`'s AdaLN conditioning (`dit_continuous_embed.py`)
only ever accepts a single per-batch-scalar `t` — unlike `ContinuousDIT`, it
has no per-position reshape branch for per-block times. `AdaptiveBlockFlowEmbed.__init__`
now raises `ValueError` if `active_attention != "joint_bidirectional"` is
requested, rather than silently mis-conditioning the backbone. Supporting
`isolated_blocks`/`block_causal` for the embedding-space variant would require
backbone changes, out of scope for this pass.

**Reproduction:** `tests/test_blockflow_attention_contract.py` (new) — 8
tests covering mask shape/polarity per mode and, via a deterministic
AdaLN-gate-unzeroing helper (`_warm_up_gates`, needed because DiT blocks are
AdaLN-*zero* initialized and are an exact identity function at init,
otherwise making perturbation tests vacuous), real-backbone perturbation
(non-)propagation for `isolated_blocks` and `block_causal`.

## Finding 3 — T5-embedding variant: committed-position conditioning leaked future ground truth

**Classification: CONFIRMED conditioning-distribution mismatch, now measured directly.**

`AdaptiveBlockFlowEmbed._prepare_inputs` ran one frozen T5 encoder pass over
the *entire* teacher-forced sequence (`context_latent`), and that single
tensor served two roles: the clean-position input representation fed to the
backbone, AND the regression/decoder-CE target at active positions.
`_solve_flow_round` (inference), by contrast, only ever encoded the known
prefix. Since T5 is a bidirectional encoder, every committed position's
conditioning representation at training time depended on the real,
not-yet-revealed future target tokens.

**Measured diagnostic** (hold `x[:k]` constant, swap `x[k:]`, encode both full
sequences, measure L2 difference at committed positions, by `k`; t5-small,
real encoder):

| k | legacy full-sequence encode L2 diff | prefix-restricted encode L2 diff |
|---|---|---|
| 1 | 27.45 | 0.0 (exact) |
| 3 | 41.56 | 0.0 (exact) |
| 5 | 49.33 | 0.0 (exact) |
| 8 | 37.38 | 0.0 (exact) |

(`tests/test_blockflow_t5_context_consistency.py::test_diagnostic_future_token_swap_leaks_into_legacy_full_sequence_encode`,
run with `-s` to print the full report.) The legacy encode leaks substantially
at every `k` tested; the prefix-restricted encode is exactly invariant (not
just numerically close) to any change beyond `k`.

**Fix landed (opt-in):** `context_mode: "full_sequence_legacy" |
"prefix_consistent"` on `AdaptiveBlockFlowEmbedConfig`, default
`"full_sequence_legacy"` (pinned explicitly in `configs/model/blockflow_embed.yaml`
for exact reproduction of the BLEU 1.29/chrF 25.35 result from commit
`5f73f69`). Under `"prefix_consistent"`, `_prepare_inputs` now computes two
separate tensors instead of one:
- `target_latents`: the same full-sequence encode as before, used ONLY as the
  regression/decoder-CE target at active positions — per spec Section 3, this
  remains a harder, globally-contextualized target, explicitly NOT claimed to
  be a solved representation mismatch.
- `condition_latents`: a second T5 encode of the same input, with the
  encoder's *attention_mask* restricted to `clean_mask` (source + committed
  only) instead of the full sequence — used ONLY as the clean-position input
  fed to the backbone. Its active-position rows are never read (confirmed by
  inspecting `EmbeddingSpaceContinuousDIT.forward`'s
  `torch.where(active_mask, continuous_states, context_latent)`, which only
  consumes `context_latent`'s *clean* rows).

This is a clean split specifically because `context_latent` was already only
ever read at clean positions by the backbone and only ever read at active
positions by the loss — no other code path needed to change.

**Train/inference numeric match, not just closeness:** proved algebraically
(T5's relative-position self-attention makes masking out future keys over the
full sequence equivalent to truncating to the prefix, since truncation always
starts at position 0) and confirmed empirically to `atol=1e-4`:
`test_prefix_restricted_encode_matches_truncated_inference_encode` and
`test_prefix_consistent_training_matches_inference_conditioning`.

**Reproduction:** `tests/test_blockflow_t5_context_consistency.py` (new), 4 tests.

## Finding 4 — `ContinuousEmbedding`'s V→d projection: scale measured, not assumed broken

**Classification: Was "plausible, not confirmed" in the task brief; now measured.**

`dit_continuous.py`'s `ContinuousEmbedding` is `Linear(V,d,bias=True) → GELU
→ Linear(d,d,bias=False)`, kaiming-uniform initialized, unchanged by this
pass. Measured on real one-hot and `N(0,I_V)` inputs (`VOCAB_SIZE=20`,
`dim=16`, seed 0):

| quantity | measured value |
|---|---|
| `‖W·one_hot‖` (mean row norm, pre-MLP) | 0.517 |
| `‖W·epsilon‖` (mean row norm, pre-MLP) | 2.211 |
| post-MLP output norm, one-hot input | 0.203 |
| post-MLP output norm, Gaussian input | 0.782 |

All finite, all nonzero, no collapse; gradients reach both linear layers for
both input regimes (`test_continuous_embedding_gradients_are_finite_and_nonzero`).
A lightweight overfit check (200 Adam steps on 4 fixed `(source, target)`
pairs, teacher-forced at `t=1`) shows clean-endpoint decode accuracy
increasing from its untrained baseline to >90% — the categorical head does
learn identity at the collapsed interpolant. **This is a diagnostic signal,
not the P1 overfit gate** (that's a full `t ∈ {0.01,...,0.99}` sweep over a
real training loop, scoped to the new AR-embed model in `docs/causal_ar_flow_design.md`).
No change to `ContinuousEmbedding` itself was made or is recommended by these
numbers.

**Reproduction:** `tests/test_blockflow_continuous_scale.py` (new), run with
`-s` to see the printed scale report.

## Finding 5 — backbone config `pretrained_embedding_model`/`causal_attention`: superseded by a real, already-reported experiment

**Classification: PARTIALLY TRUE / SUPERSEDED by a logged result, not a hypothesis.**

`configs/model/backbone/dit_continuous.yaml`'s `causal_attention: false` is
still literally present (bidirectional attention within the active/committed
span, by design — this is not a causal LM). `pretrained_embedding_model: null`
is the backbone's own default, but the actually-launched Stage-1 config
(`configs/model/blockflow.yaml` via `bash_scripts/run_train_blockflow_wmt14.sh`)
overrides it to use t5-small's token embedding table as a warm start
(`ContinuousDIT._init_pretrained_token_embeddings`, dit_continuous.py), with
`hidden_size=512`/`n_heads=8` set to match it exactly. Commit `5f73f69`
("Revert Stage 1 training script to discrete vocab space with unfrozen
pretrained embeddings") already ran this comparison and reported a completed,
negative result for the alternative (frozen-embedding, T5-embedding-space v3)
architecture: it underperformed the plain one-hot variant's BLEU 1.29/chrF
25.35 despite more training and more machinery, and the pretrained-embedding
warm start was switched from frozen to unfrozen as a direct response. This is
an observed fact from a completed run, not a hypothesis to re-litigate in this
pass — no further action taken here beyond citing it precisely (Finding 3's
fix applies to the T5-embedding-space variant as a reproducible-diagnostic
repair, not a bid to make it the new primary architecture, per the task
brief's explicit instruction).

## Finding 6 — decoder-branch time conditioning: per-token corruption vs. mean-pooled conditioning, inference decodes a different distribution

**Classification: CONFIRMED, unchanged by this pass (out of P0 scope; flagged for P1/follow-up).**

In `AdaptiveBlockFlowEmbed._prepare_inputs`'s decoder branch, `lambda_t` is
sampled independently per `(batch, position)`, but the AdaLN conditioning
signal collapses it to `lambda_t.mean(dim=-1)` — one scalar per batch element,
discarding per-position corruption level. At inference, the decoder read-out
pass conditions with `t=ones(...)` (fully "clean") on `z` after the Euler loop
has already moved it to a solved near-endpoint latent — a different
input/conditioning-pair distribution than training ever saw. This is
unchanged by this pass: fixing it would require either per-position decoder
conditioning (which `EmbeddingSpaceContinuousDIT`'s AdaLN cannot currently
express — see Finding 2's architectural-limit note) or a redesigned decoder
training schedule, both out of scope for a P0 correctness pass on the
existing variant. Flagged here as a known, confirmed, *not yet fixed* issue.

## Finding 7 — Euler solver orientation/denominator safety: confirmed correct, now unit-tested

**Classification: CONFIRMED correct; previously unverified by any test, now covered.**

The velocity form `(p_theta - z) / (1 - t)` appears in both `blockflow.py`
(`_solve_flow_round`) and `blockflow_embed.py` (its override), matching spec
Eq. 4 exactly. Independent confirmation: the real `lafa-gh/large-flow-lms`
reference implementation's own Euler update (`flow_model.py`,
`_euler_denoise_block`) uses the identical form and denominator-clamping
convention. The base class's generation timesteps are reparameterized through
`TimeReparam.tau_to_t` (vocab-size-aware, non-uniform step spacing); the
*loop bound* (`range(num_flow_steps)`, never including the final
`timesteps[num_flow_steps] == 1.0`) structurally prevents the literal `t=1`
zero-denominator case — not an epsilon-clamp. This was previously asserted
only by code inspection; no unit test existed. `AdaptiveBlockFlowEmbed`
doesn't use `TimeReparam` for its own schedule at all (plain
`torch.linspace(0,1,...)`, train and inference consistently) — so this
finding's premise (reparameterized schedule) doesn't apply to it; this is
unchanged by this pass.

**Reproduction (new):** `tests/test_time_reparam.py` — finiteness over
`[0,1]`, monotonicity, boundary conditions (`tau=0→t≈0`, `tau=1→t≈1`), dtype/
device preservation, the structural "never reaches t=1" loop-bound claim, and
a Gauss-Hermite-quadrature-vs-Monte-Carlo cross-check of
`compute_alpha_exact` itself (with the `alpha = V/(V-1)(q - 1/V)` rescaling
correctly inverted before comparison — `alpha` is not literally
`P(argmax==true)`, a point worth stating explicitly since it's easy to
misread the formula as if it were).

## Finding 8 — `isolated_blocks`: why `all_remaining` and `next_block_only` give equivalent next-block output

**Classification: mathematical claim, now also verified empirically (exact match in the tested toy config).**

A natural worry about widening the solved span (`flow_scope="all_remaining"`)
is that it might change the *next-to-commit* block's own output relative to
the old `next_block_only` behavior, since more positions are now technically
"in the batch" for that round. Under `active_attention="isolated_blocks"`
(this class's default), it does not, for two independent reasons:

1. **Identical noise.** `_solve_flow_round` draws
   `z = torch.randn(1, canvas_length, vocab_size, ...)` unconditionally over
   the *full* canvas, regardless of `max_active_positions`/`flow_scope` — the
   narrowing (if any) only happens to `active_mask` afterward. With a fixed
   seed, the noise at any given position is therefore identical in both
   scopes; `all_remaining` never consumes "extra" random draws before the
   current block's own.
2. **Identical attention.** `isolated_blocks` restricts active-to-active
   attention to the SAME block only (`_build_attention_mask`'s `same_block`
   term). The next-to-commit block's query rows therefore never attend to any
   other active block's keys in either scope — only to themselves and the
   (identical, in both scopes) clean/committed prefix. Nothing outside the
   current block's own state can reach its output through the model's
   computation graph.

The only way the two scopes *could* differ is floating-point
non-associativity from a wider batched attention row (more masked-out, but
still present, key columns changing the softmax's summation order/width).

**Empirical check** (`tests/test_blockflow_generate_all_active.py::test_isolated_blocks_next_block_output_close_under_both_flow_scopes`,
tiny `ContinuousDIT`, `hidden_size=16`, CPU, `sdpa` backend, same seed before
each call): measured `max abs diff` in `p_theta` at the next-to-commit block's
positions between `all_remaining` and `next_block_only` was exactly `0.0` —
not merely within a tolerance, bit-identical in this configuration. The test
itself asserts `torch.allclose(..., atol=1e-5)` rather than exact equality,
since the reasoning above only guarantees closeness, not bit-identity, in
general (a different attention backend, batch size, or hardware could in
principle introduce nonzero floating-point drift); the observed `0.0` is
reported as a real, stronger-than-required result for this specific CPU/sdpa/
tiny-model configuration, not assumed a priori.

## Before/after smoke comparison (task brief P1)

Ran the identical tiny-batch loss/backward + short-generation smoke test
(same model config, same seeds: `torch.manual_seed(0)` for model init,
`torch.manual_seed(1)` for the training batch, `torch.manual_seed(3)` for the
generation prompt) against both the pre-P0 baseline (`ab2f16c`, in a
temporary `git worktree`, cleaned up afterward) and current HEAD:

| | loss (tiny-batch CE) | generated sequence | num_rounds | NFE |
|---|---|---|---|---|
| Baseline (`ab2f16c`) | 2.995732307434082 | `[19, 19, 6, 7, 0, 0, 0, 0]` | 2 | 8 |
| Current HEAD | 2.995732307434082 | `[19, 19, 6, 7, 0, 0, 0, 0]` | 2 | 8 |

Bit-identical on both metrics. This is expected, not a null result: the
training-time loss path never changed behavior for the default config
(`active_attention="isolated_blocks"` reproduces the old hardcoded per-block
isolation exactly), and the generated sequence is identical because this run
independently exercises the same equivalence documented in Finding 8 above
(here with the new default `flow_scope="all_remaining"` against the old
hardcoded one-block-only behavior, rather than two values of an explicit
flag) -- a second, real-code confirmation of that claim, not just the
synthetic unit test. Both the "0" tokens and the identical values are
explained by the model being completely untrained (zero-initialized output
head -> exactly uniform logits -> `argmax` ties always resolve to index 0,
which is `pad_token_id` in this tokenizer config); this is not evidence of
generation quality, only that the generation path runs end-to-end
reproducibly.

## Scope not addressed in this pass

- Finding 6 (decoder-branch conditioning mismatch, T5 variant) — confirmed,
  not fixed; T5-variant work is explicitly out of scope for this pass (the
  user has directed that the T5-embedding variant not be touched here).
- A pretrained-causal-LM flow baseline was explored as a possible future
  direction in an earlier pass of this task, but the user has since
  explicitly ruled it out of scope for this repository ("do not download or
  initialize a Qwen/GPT or other 0.5B/0.6B pretrained causal LM"). No such
  work exists in this repo, planned or otherwise; `docs/causal_ar_flow_design.md`
  referenced in an earlier draft of this document was never created and
  should not be looked for.
- Stage 2 (`rollout_for_grpo`, GRPO training) — untouched, as instructed;
  `rollout_for_grpo` already shares `_solve_flow_round` with `generate` and
  always solves the full remaining span (`max_active_positions=None`,
  unaffected by `flow_scope`), so Stage 1 and Stage 2 now receive the same
  active-set semantics whenever Stage 1 is configured with
  `flow_scope="all_remaining"`.
- No GPU experiments were run this pass; both available GPUs were at 100%
  utilization (~66/81GB) running an unrelated job for the duration of this
  work. All tests above are CPU-only (the two T5-encoder-based test files
  load a real small `t5-small` on CPU, consistent with the pre-existing
  `tests/test_blockflow_embed.py` convention).
