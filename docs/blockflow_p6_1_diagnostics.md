# P6-1: gradient-ratio, Euler-trajectory-vs-interpolant, and noise-sensitivity diagnostics

No training (one throwaway backward pass per gradient probe, no optimizer
step; everything else is forward-only). Checkpoints: 8k unnormalized
(`shared_linear`), 16k plain and 16k normalized (both resumed from the
identical 8k checkpoint per `docs/blockflow_p5_normalization_comparison_results.md`),
16k P3 MLP (context).

## 0. Bug found during this phase (fixed)

`scripts/eval/generate_samples_blockflow.py`'s CLI `--continuous-embedding-type`
argparse `choices` list (line ~324) was `["mlp", "shared_linear"]` -- never
updated when `shared_linear_normalized` was added. The underlying functions
(`build_lm1b_blockflow_model`/`load_blockflow_checkpoint`) already accepted
the value correctly; only the CLI entry point rejected it outright
(`error: argument --continuous-embedding-type: invalid choice:
'shared_linear_normalized'`). Fixed to `["mlp", "shared_linear",
"shared_linear_normalized"]`. This did not corrupt any previously-reported
number (prior normalized-checkpoint evaluations this session used direct
Python calls to the same underlying functions, bypassing this CLI), but it
is a real, confirmed configuration gap -- anyone using the standard
CLI/watcher pipeline (`periodic_real_checkpoint_eval.py`) on a normalized
checkpoint would have hit a hard crash. Covered by a new regression test
(`test_wrong_embedding_mode_produces_different_output_not_silently_identical`
guards the related silent-wrong-mode risk; the CLI fix itself has no
dedicated test since `tests/test_generate_samples_blockflow.py`'s existing
5 tests re-passed after the fix, confirming no regression).

## 1. Gradient-norm ratio (shared embedding vs. first transformer block)

One throwaway forward+backward (teacher-forced CE, real training path via
`model.forward(..., compute_loss=True)` under `force_full_active_revelation`),
gradients inspected then discarded, no optimizer step.

| model | tau | embed grad norm | block0 grad norm | ratio (embed/block0) |
|---|---|---|---|---|
| unnormalized_8k | 0.1 | -- | -- | **6.595** |
| unnormalized_8k | 0.9 | -- | -- | **3.736** |
| normalized_16k | 0.1 | -- | -- | **0.484** |
| normalized_16k | 0.9 | -- | -- | **0.404** |

(Raw norms in `/tmp/p6_1_gradient_and_trajectory.json`, not reproduced here;
ratio is the headline number.) In the unnormalized model, the shared
embedding receives 3.7-6.6x MORE gradient signal than the first transformer
block at these tau values. In the normalized model, that relationship
flips and compresses: the embedding receives LESS gradient than block0
(0.40-0.48x). The normalization divisor, applied before the embedding
enters the network, measurably suppresses the gradient magnitude reaching
`vocab_embed.embedding` relative to downstream layers -- consistent with
(not proof of) slower effective learning of the embedding matrix under
normalization.

## 2. Euler-trajectory-vs-training-interpolant comparison

Fixed committed prefix, fixed Gaussian seed, one generation round, 8 Euler
steps; compared against a freshly-built training interpolant at each
matching physical `t`.

**Raw `||z_t||` (solver vs. interpolant) -- matches closely for both
models, confirming no train/inference mismatch in `z` itself:**

| model | t | solver \|\|z\|\| | interpolant \|\|z\|\| |
|---|---|---|---|
| unnormalized_8k | 0.000 | 174.95 | 174.80 |
| unnormalized_8k | 0.842 | 27.71 | 27.68 |
| normalized_16k | 0.000 | 174.50 | 174.57 |
| normalized_16k | 0.842 | 27.64 | 27.66 |

**Post-embedding RMS of the interpolant at each t -- this is where the two
models diverge sharply:**

| model | t=0.000 | t=0.745 | t=0.842 | range |
|---|---|---|---|---|
| unnormalized_8k | 5.954 | 1.521 | 0.947 | **6.3x** |
| normalized_16k | 0.0343 | 0.0344 | 0.0346 | **1.01x (flat)** |

**Headline finding, new in this phase:** the normalization formula doesn't
just rescale the extremes (t=0 vs t=1) as intended -- it collapses almost
ALL time-dependent variation in the active embedding's magnitude across the
entire observed range. The unnormalized embedding's magnitude varies 6.3x
across these t values, which is itself a signal the network can exploit as
an implicit noise-level cue (on top of the explicit AdaLN time
conditioning). The normalized embedding's magnitude is flat to within 1%
across the same range -- it has removed that magnitude-based cue almost
entirely, not merely "equalized" scale between t=0 and t=1 as the formula's
motivation intended. This is a second, independent, measured reason
(alongside the gradient-ratio finding above) the normalized variant could
learn more slowly or poorly than the gradient-ratio finding alone would
suggest.

## 3. Noise-sensitivity / generation diagnostic

Fixed-seed-family generation, N=40/model, `flow_scope=next_block_only`,
Gaussian residual OFF, same commit size/Euler steps.

| model | distinct-1 | distinct-4 | 4-gram repeat rate | mean entropy@commit (nats) |
|---|---|---|---|---|
| plain (shared_linear, 16k) | 0.845 | 1.000 | 0.0000 | 8.061 |
| normalized (16k) | 0.882 | 1.000 | 0.0000 | 9.412 |
| mlp (16k, context) | 0.882 | 1.000 | 0.0000 | 8.453 |

**No diversity collapse and no repetition in any variant** -- distinct-1/4
are comparable across all three (normalized is not lower, if anything
marginally higher), and 4-gram repetition is zero everywhere. This rules
out "normalization collapses sampling diversity / causes mode collapse" as
the failure mechanism. Instead, normalized shows measurably HIGHER
commit-time entropy (9.41 vs. 8.06-8.45) -- it remains more uncertain at
the moment of commitment than either baseline, consistent with "a weaker,
less-informed denoiser" rather than "a denoiser that collapsed onto a
narrow repetitive mode." gen_ppl not computed in this phase (auxiliary
metric per the task brief; the P5 docs already established it's noisy at
this scale and not a reliable ranking signal on its own).

## 4. Regression tests

Added to `tests/test_shared_linear_normalized_embedding.py` (24 tests
total now, up from 21):
- `test_normalized_uses_physical_t_not_a_decoupled_tau_like_variable`
- `test_normalized_training_and_inference_call_sites_agree_given_same_z_t`
- `test_wrong_embedding_mode_produces_different_output_not_silently_identical`

All 24 pass. Full suite: **164 passed**, same 6 pre-existing unrelated
failures (expired HF OAuth token, `test_build_lm1b_mauve_reference.py`/
`test_compute_gen_ppl.py`, confirmed unrelated to this work across multiple
prior phases this session) -- zero new regressions, confirmed by re-running
`tests/test_generate_samples_blockflow.py` (5/5 still pass after the CLI
choices fix).
