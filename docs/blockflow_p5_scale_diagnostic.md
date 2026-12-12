# P5 Part A: shared-linear activation-scale diagnostic

Script: `scripts/eval/diagnose_shared_linear_scale.py`. Read-only/inference-
only (one throwaway backward pass per tau for gradient sanity, never applied
via an optimizer, no checkpoint or weight mutation). 16 real LM1B test
sequences, `dataset_seed=20261211`, `base_seed=20261211`, real (non-forced)
revelation-mask sampling so genuine active AND clean/committed positions
co-occur in the same batch (the `force_full_active_revelation` helper from
`gaussian_evidence_channel.py` was deliberately NOT used here -- it makes
every position active, leaving zero clean positions to compare against).

## Measured active/clean RMS ratio (`z_tau @ E` vs `E[token]`), per tau

| tau | init (untrained) active RMS | init clean RMS | init ratio | 8k ckpt active RMS | 8k ckpt clean RMS | 8k ckpt ratio |
|---|---|---|---|---|---|---|
| 0.00 | 6.306 | 0.0359 | **175.7** | 5.924 | 0.1239 | **47.8** |
| 0.10 | 1.666 | 0.0359 | 46.4 | 1.569 | 0.1239 | 12.7 |
| 0.30 | 1.380 | 0.0359 | 38.4 | 1.303 | 0.1239 | 10.5 |
| 0.50 | 1.233 | 0.0359 | 34.4 | 1.166 | 0.1239 | 9.4 |
| 0.70 | 1.115 | 0.0359 | 31.0 | 1.056 | 0.1239 | 8.5 |
| 0.90 | 0.978 | 0.0359 | 27.2 | 0.929 | 0.1239 | 7.5 |
| 0.99 | 0.835 | 0.0359 | 23.3 | 0.798 | 0.1239 | 6.4 |

n=425 active / n=80 clean valid positions per tau (consistent across tau
since revelation-mask sampling is seeded identically). The task brief's
back-of-envelope Kaiming-uniform-init prediction (~6.3 active vs ~0.036
clean RMS at tau=0, V=30522, d=256) is confirmed almost exactly at init
(6.306 vs 0.0359) -- it is accurate as an INIT-ONLY hypothesis, exactly as
labeled.

**8k of training has partially, but not fully, equalized this.** The clean
RMS grew 3.4x (0.036 -> 0.124) and active RMS shrank slightly; the ratio
dropped from 175.7x to 47.8x at tau=0, and from 23.3x to 6.4x at tau=0.99 --
real, substantial compensation, but a 6-48x scale gap between the noisy
active signal and the clean signal still persists at 8k steps, across the
entire tau range. Whether this residual gap is harmful is NOT established by
this measurement alone (see Part B, `docs/blockflow_p5_time_bin_results.md`,
for the downstream accuracy comparison this ratio alone cannot answer).

## MLP-context comparison (architecturally different, not apples-to-apples)

| tau | MLP 8k active RMS | MLP 8k clean RMS | MLP 8k ratio |
|---|---|---|---|
| 0.00 | 0.679 | 0.0367 | 18.5 |
| 0.10 | 0.164 | 0.0367 | 4.5 |
| 0.50 | 0.125 | 0.0367 | 3.4 |
| 0.90 | 0.105 | 0.0367 | 2.9 |
| 0.99 | 0.094 | 0.0367 | 2.6 |

The MLP's 2-layer (`Linear->GELU->Linear`) continuous embedding produces a
much smaller, much more stable active/clean ratio (2.6-18.5x vs
shared-linear's 6.4-47.8x at the same 8k step count) -- plausibly because
the intermediate nonlinearity and second linear layer act as an implicit
compression/normalization the raw `z_tau @ E` matmul doesn't have. This is
suggestive context, not a controlled ablation (the embeddings are
structurally different modules), reported honestly as such.

## Downstream pipeline (pre-block-0, post-norm1, logits)

All pre-block-0 hidden states, post-`norm1` activations, and final logits
were finite (no NaN/Inf) at every tau, for both the init and 8k
shared-linear models. `LayerNorm` (the backbone's `norm1`) measurably
compresses the raw active/clean gap already by the time the first block's
attention/MLP run -- post-norm1 active/clean RMS ratios are much closer to
1 than the raw embedding-level ratios above (full per-stage numbers in the
raw JSON at `/scratch/khiem.tran@ad.wsu.edu/blockflow_p5_eval/scale_diagnostic.json`).
This is consistent with the task brief's own caution: "constant rescaling
... does not intrinsically improve signal-to-noise" and normalization "may
partially compensate" -- it does appear to partially compensate here, at
the activation-norm level, but that does not by itself establish anything
about prediction quality (see Part B).

## Gradient sanity (8k checkpoint, throwaway backward pass, no weight update)

| tau | `vocab_embed.embedding` grad finite | grad norm |
|---|---|---|
| 0.1 | true | 1.887 |
| 0.5 | true | 1.949 |
| 0.9 | true | 1.971 |

No instability detected. Gradients are finite and of comparable magnitude
across tau.

## Real training-time `t` samples (via `_sample_active_flow_time`)

4 draws: `t` mean 0.794-0.800, range [0.623, 0.865] -- consistent with
`TimeReparam`'s known concentration of training time in a narrow high-t band
for this vocab size (documented elsewhere this session); not itself a new
finding, included for completeness.

## Interpretation

This is a measured scale imbalance, not a hypothesis -- it is real and
persists (if shrinking) through 8k steps. **It is not, by itself, evidence
that this imbalance is the cause of any generation-quality problem** -- per
the task brief's own instruction, a scale mismatch is not claimed to be the
root cause without observing downstream effects. See
`docs/blockflow_p5_time_bin_results.md` for the actual downstream accuracy
comparison.
