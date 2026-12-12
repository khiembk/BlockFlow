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

## P1 normalization ablation

Implemented (code + tests only -- **no training launched, no checkpoint
touched**), gated on the scale imbalance measured above:
`continuous_embedding_type="shared_linear_normalized"`, a new value
alongside the existing `"mlp"` (default) and `"shared_linear"` in
`src/backbone/dit_continuous.py`. Default remains `"mlp"`; both existing
modes are unchanged (see regression test below).

### Formula as implemented

For active positions only:
```
h_tilde = (z_t @ E) / sqrt(t**2 + (1-t)**2 * vocab_size)
```
`E` = `self.vocab_embed.embedding` (the same shared parameter as plain
`shared_linear` -- no new `nn.Parameter`, this is a pure runtime
computation). At `t=1` the denominator is exactly 1 (reduces to plain
`shared_linear`); at `t=0` it is `sqrt(vocab_size)`. The denominator is
`>=1` for any `t` in `[0,1]`, so this never divides by zero.

**Physical time, not reparameterized time** (the task brief's own biggest
warning for this section): `t` must be the actual value used to build
`z_t = (1-t)*epsilon + t*one_hot(y)` -- `AdaptiveBlockFlow`'s
`_time_reparam.tau_to_t(...)`-mapped value, passed through from
`ContinuousDIT.forward`'s existing `t` argument (already available there
before `_embed_continuous` is called; threading it through required no
change to any call site outside this file). Not the raw pre-reparam
uniform sample, not an Euler step index.

Computed in fp32 regardless of ambient dtype/autocast (cast back to the
projection's original dtype at the end) -- plain elementwise division isn't
one of autocast's registered lower-precision ops (unlike the `@`/`matmul`
plain `shared_linear` already relies on), so doing it explicitly avoids
relying on dtype-promotion behavior that isn't actually guaranteed here.

Handles both `t` shapes already used elsewhere in this file
(`apply_gaussian_evidence_residual` in `src/denoiser/blockflow.py` uses the
identical broadcasting convention): `(B,)` (shared across all positions) or
`(B,L)` (per-position, e.g. `isolated_blocks` training). Clean/committed
positions never touch this formula at all -- only the active/continuous
branch does, via the existing `torch.where(active_mask...)` routing in
`ContinuousDIT.forward`, unchanged.

`gaussian_logit_residual` remains an orthogonal, independent config flag --
no new interaction code was added, and none is needed; the task brief's
instruction not to simultaneously enable both is satisfied by simply not
writing any code that couples them.

### Tests

`tests/test_shared_linear_normalized_embedding.py` -- **21 passed**:
exact-formula checks at t=0 and t=0.5 against hand-computed values,
near-t=1 convergence to the unnormalized projection (finite throughout),
`(B,)`/`(B,L)` broadcasting correctness (including a check that distinct
per-position times are NOT collapsed onto one value), clean-position
byte-identity across all three modes, forward+backward finiteness across
5 physical times under both plain fp32 and `amp_bf16` autocast, exact
default-off compatibility (`mlp`/`shared_linear` outputs unchanged by this
mode's existence), and a parameter-registration check (identical parameter
set to plain `shared_linear` -- no new/duplicate parameter).

Full suite: **161 passed**, the same 6 pre-existing environment failures
(`test_build_lm1b_mauve_reference.py`/`test_compute_gen_ppl.py`, expired HF
OAuth token, confirmed unrelated to this or any prior change this session)
-- zero regressions, up from 140 passed before this file's 21 new tests.

### Status: untrained, by design

**This phase only proves the code is correct and numerically stable -- it
does not show that normalization improves denoising accuracy or generation
quality.** That question requires an actual training run, which is
explicitly out of scope here and has not been started. Whether to spend
compute training this mode is a separate decision for
`docs/blockflow_p5_decision.md` to make, informed by this implementation's
correctness (established) and the Part A/B measurements above (which this
mode is a candidate response to, not yet a tested fix).
