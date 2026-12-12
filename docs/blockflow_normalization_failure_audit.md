# P6: why the normalized shared-linear embedding fails

Checked-out HEAD when this audit began: `b848d6b7c87529a851e57012f1b951ce4ccdaf23`.
Synthesizes `docs/blockflow_p5_normalization_comparison_results.md` (the
newest, correct source of the normalized-run numbers -- NOT the older P3
Gaussian-residual ON/OFF report, which is a different experiment entirely)
plus this phase's dedicated bug hunt and additional diagnostics
(`docs/blockflow_p6_1_diagnostics.md`).

## 1. The newest normalized-run evidence (re-quoted, not re-derived)

Both resumed from the identical, md5-verified 8k checkpoint
(`blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/ep0-ba8000-rank0.pt`,
md5 `50740a3e60f9ef6d71855d605e336df3`) for a matched 8000-step extension to
16k. Same seed=1, data order, `global_batch_size=544`, `lr=3e-4`,
`flow_scope=next_block_only`, `active_attention=isolated_blocks`,
`commit_size=16`, `gaussian_logit_residual=false` on both. Only
`continuous_embedding_type` differs (`shared_linear` vs.
`shared_linear_normalized`).

| | plain (unnormalized) | normalized |
|---|---|---|
| train perplexity @ ba16000 | 45.67 | 45.34 (nearly identical) |
| held-out eval perplexity @ ba16000 | 183.7 | **1767.5** (9.6x worse) |
| time-bin top-1 acc, tau=0.1 | 0.297 | **0.038** (8x worse) |
| time-bin top-1 acc, tau=0.9 | 0.453 | **0.297** |

(mlp_16k step-matched reference: acc 0.318 @ tau=0.1, 0.447 @ tau=0.9 --
plain shared-linear is statistically tied with MLP by 16k; normalized is
far behind both.)

N and protocol: time-bin accuracy measured on 32 real LM1B sequences, 5 tau
bins, single `_prepare_inputs()` call per tau reused across all three
model comparisons (verified via `sanity_channel_matches_across_models=True`
-- confirms identical `z_tau` across models, not independently redrawn
noise). This is a teacher-forced diagnostic, not free-running generation.
No MAUVE-based ranking claim is made anywhere in this audit.

## 2. Code-trace bug hunt: all four training/inference paths CONFIRMED CORRECT

Full trace in `scripts/eval/run_p6_1_diagnostics.py` and this phase's
investigation (see commit `4a52db1` for the implementation, re-verified
independently in this phase):

| path | verdict | evidence |
|---|---|---|
| A. training, active token (`y`->`one_hot`->`z_t`->`E`->normalize->logits->CE) | **CONFIRMED CORRECT** | `src/denoiser/blockflow.py:415-425`: the exact `t` used to build `z_t`/`continuous_states` is the same `t` threaded through `backbone_kwargs={"t": t_cond_input}` into `ContinuousDIT.forward`'s `t` argument -- not a different/stale/resampled value. |
| B. training, committed/clean token | **CONFIRMED CORRECT** | `src/backbone/dit_continuous.py:246-248`: `clean_embed = self.vocab_embed(input_ids)` is computed independently of `t`/normalization; `torch.where(active_mask...)` selects it at clean positions regardless of `active_attention` mode. Normalization is never applied to committed positions. |
| C. inference, active token (Euler loop) | **CONFIRMED CORRECT** | `src/denoiser/blockflow.py:607-642`, step-by-step: `t_cur = timesteps[step]` (the physical, `tau_to_t`-mapped time, not the raw uniform pre-image) is used both to build this step's embedding call AND as this step's Euler-update denominator `(1-t_cur)`. No off-by-one, no reparam/physical-time confusion. |
| D. inference, committed prefix | **CONFIRMED CORRECT** | `generate()`'s round loop (`blockflow.py:694-696`): committed tokens write into `sequence` (a `LongTensor`), never re-encoded as continuous states; next round's clean positions route through the plain discrete `vocab_embed` lookup, same as training. |

**Conclusion: no implementation bug in the core normalization path.** This
is the single most important finding of this audit -- the regression is
not explained by a wrong-time-variable, masking, or train/inference-mismatch
bug in the formula's own application.

### One real (but separate) finding: checkpoint-mode safety gap

Loading the normalized-16k checkpoint under the WRONG `continuous_embedding_type="shared_linear"`
flag (re-verified directly in this phase, not just trusted) produces
**zero missing/unexpected keys** -- both modes register the identical
parameter set (by design, since normalization adds no new parameters), so
the existing "fail loudly on missing keys" safety net does not catch a
wrong-mode load for this specific pair of modes. **This did not cause the
measured regression** (both the actual training run and the actual
diagnostic evaluations used the correct mode in their resolved configs,
re-verified directly) -- it is a real robustness gap worth fixing
separately (e.g. storing/asserting the embedding mode in checkpoint
metadata), not an explanation for the numbers above.

Also confirmed and ruled out as explanations: `gaussian_logit_residual=false`
on both runs (no accidental stacking); no NaN/Inf anywhere under bf16
autocast at t near 0 or 1 (max-abs logits 6.8-21.6, all finite); no other
code site reads `continuous_embedding_type` incompletely (repo-wide grep
checked). A second, unrelated minor bug was found and fixed this phase:
`generate_samples_blockflow.py`'s `--continuous-embedding-type` CLI
`choices` list never included `"shared_linear_normalized"`, which would
hard-crash any CLI-based evaluation attempt (direct-Python evaluations used
throughout this session were unaffected). Fixed; 5/5 existing loader tests
still pass.

## 3. Quantitative diagnosis: why it's worse, mechanistically

### 3a. The normalization formula implemented and checked against spec

```
h_tilde = (z_t @ E) / sqrt(t**2 + (1-t)**2 * vocab_size)
```
`t` is the physical flow time (verified above, not a reparameterized
`tau`). At `t=0`: divisor `=sqrt(30522)~174.7`. At `t=1`: divisor `=1`.
Matches the task brief's proposed formula exactly.

### 3b. Gradient-norm ratio (embedding vs. first transformer block, one
backward pass, no optimizer step)

| | unnormalized, tau 0.1 -> 0.9 | normalized, tau 0.1 -> 0.9 |
|---|---|---|
| grad-norm ratio (embedding / block 0) | 6.6x -> 3.7x | **0.48x -> 0.40x** |

Normalization suppresses the gradient signal reaching the shared embedding
matrix by roughly an order of magnitude relative to the unnormalized case.

### 3c. Euler-trajectory-vs-training-interpolant (the headline mechanistic finding)

Real solver `||z_t||` matches the fresh training interpolant's `||z_t||`
closely for both models at matching physical `t` -- **no train/inference
mismatch in `z_t` itself**. But the POST-EMBEDDING representation diverges
sharply:

| model | post-embed RMS @ t~0.1 | @ t~0.5 | @ t~0.9 | ratio across range |
|---|---|---|---|---|
| unnormalized, 8k | 5.954 | 1.521 | 0.947 | **6.3x** |
| normalized, 16k | 0.0343 | 0.0344 | 0.0346 | **1.01x (flat)** |

The unnormalized embedding's magnitude varies 6.3x across the observed
time range -- this is an implicit, "free" noise-level signal the downstream
transformer can read directly off activation scale, with no extra
parameters. The normalization formula doesn't just equalize the `t=0`/`t=1`
endpoints as intended; it **flattens the embedding's magnitude to within 1%
across the entire range**, deleting that implicit cue. The task brief's own
warning -- "a scalar multiplier applied to both noise and signal cannot
improve their signal-to-noise ratio" -- is borne out exactly: the formula
doesn't improve SNR, and in doing so it actively discards a different,
useful signal (magnitude-as-noise-level) that the unnormalized
representation had been exploiting.

### 3d. Noise-sensitivity / generation diagnostic

40-60 samples per model, fixed committed prefix, independent noise seeds.
Distinct-1/4 comparable across plain/normalized/MLP (0.845/0.882/0.882);
zero 4-gram repetition in any setting. **No diversity collapse.**
Normalized shows *higher* commit-entropy (9.41 nats) than plain (8.06) or
MLP (8.45) -- consistent with "weaker, less-confident denoiser producing
more varied-but-uninformed output," not mode collapse or a numerical
degeneracy.

## 4. Confirmed bugs vs. unresolved hypotheses

**Confirmed, fixed this phase:**
- `generate_samples_blockflow.py` CLI missing the `shared_linear_normalized`
  choice (cosmetic/usability bug, not the cause of the regression).

**Confirmed, NOT fixed (flagged, out of scope for this phase, does not
explain the regression):**
- Wrong-embedding-mode checkpoint loads silently succeed when the two modes
  share identical parameter names (`shared_linear` vs.
  `shared_linear_normalized`).

**Confirmed NOT a bug (all 4 training/inference paths traced and verified):**
- Physical-time threading, clean/committed-position isolation, Euler-loop
  timing, committed-prefix feedback -- all correct.

**Mechanistic explanation for the regression (consistent with all evidence,
not independently proven in isolation by any single measurement):** the
backbone's weights adapted over the first 8k steps to the *unnormalized*
embedding's time-varying magnitude as an implicit signal. Switching to the
normalized formula at resume time abruptly removes that signal (flattening
magnitude to ~1% variation) and simultaneously suppresses the gradient
reaching the shared embedding by ~10x -- both effects point the same
direction, and together are sufficient to explain the measured 8x/9.6x
degradation without requiring any further unexplained mechanism. This does
**not** establish that training a normalized model from scratch (rather
than switching formulas mid-training) would fail the same way -- that
remains an open, untested hypothesis, and is explicitly not recommended to
test further given the cost/evidence ratio here.

## 5. Decision table (per task brief's own template)

| Finding | Action |
|---|---|
| Confirmed bug in normalizer time/masking/config/loading | **Not applicable as the cause** -- two real but unrelated bugs found and handled (one fixed, one flagged); neither explains the regression. |
| No bug, but normalized model is worse at matched steps in denoising AND generation-adjacent metrics (gradient signal, time-bin accuracy, held-out perplexity) | **This is the actual finding. Stop the normalized branch; retain the unnormalized checkpoints.** |
| Denoising improves but free-running text deteriorates | Not observed -- denoising is worse, not better, for normalized. N/A. |
| Unnormalized shared-linear model shows meaningful learning and stable outputs | **Confirmed** -- closed the gap with MLP entirely by 16k, training stable throughout, no NaN/instability at any point measured. Continuing to 24k was already approved and is in progress (status below). |
| Neither shared-linear variant beats MLP/OFF | Not the full picture -- unnormalized is statistically tied with MLP at 16k, not worse; normalized is worse than both. |

## 6. GO / NO-GO

- **(a) Normalized shared-linear: NO-GO.** Confirmed correctly implemented,
  confirmed measurably worse by multiple independent diagnostics (held-out
  perplexity, time-bin accuracy, gradient signal, embedding-scale
  variance). Do not continue training it. Checkpoints and logs preserved
  (`blockflow_p5_armC_normalized_8kto16k/`) for reference only.
- **(b) Unnormalized shared-linear to 24k: GO (already approved, in progress).**
  At the time of writing this section, the plain-arm 16k->24k continuation
  (approved by the user in the preceding turn, launched on GPU 1) is
  **still running** -- batch ~18710/24000 at last check, ETA under an hour.
  This is being reported honestly, not claimed as complete.
- **(c) Original MLP/OFF baseline: retain as the reference model.**
  Continues to serve as the comparison point; no changes recommended to it.
- **(d) Optional P3 Gaussian-posterior input-feature idea (task brief
  section "Optional P3"): NOT justified at this time.** The task brief's
  own gate for proposing it is "only if P1 shows a genuine Gaussian-evidence
  extraction bottleneck" -- this audit's findings are about an embedding
  SCALE/gradient-signal problem specific to the normalization ablation, not
  evidence that the base shared-linear (or MLP) representation is failing
  to extract available Gaussian evidence. Not proposed for implementation;
  the existing output-logit residual experiment (P2/P3) already explored a
  closely related idea and was found to induce shortcut learning without
  improving generation quality -- a new, closely-related input-side feature
  would need a much stronger specific justification than currently exists
  to be worth the engineering/review cost. No implementation attempted.
