# P5-b: plain vs. normalized shared-linear, 8k->16k comparison

Per `docs/blockflow_p5_decision.md`'s recommendation: before committing to a
full 24k run of either variant, both were resumed from the IDENTICAL,
byte-verified 8k checkpoint (`blockflow_p4_armC_sharedlinear_residualOFF_8k/
checkpoints/ep0-ba8000-rank0.pt`, md5 `50740a3e60f9ef6d71855d605e336df3`)
for a matched 8000-step extension to 16k -- same seed (1), data order,
optimizer/scheduler state (resumed, not restarted -- confirmed via composer's
own "Trainer checkpoint loaded from .../ep0-ba8000-rank0.pt" log line on
both runs), `global_batch_size=544`, `lr=3e-4`. Only
`continuous_embedding_type` differs: `shared_linear` (plain) vs.
`shared_linear_normalized` (new ablation from this session, same weights,
different runtime formula only).

## Training signal

| | plain | normalized |
|---|---|---|
| train perplexity @ ba16000 | 45.67 | 45.34 (nearly identical) |
| held-out eval perplexity @ ba16000 | **183.7** | **1767.5** (9.6x worse) |

Training loss converged to essentially the same value for both -- the
divergence only shows up on held-out data, not the training objective
itself.

## Matched time-bin accuracy @ 16k (32 real LM1B sequences, same protocol as
`blockflow_p5_time_bin_results.md`)

| tau | plain_16k acc | normalized_16k acc | mlp_16k acc (step-matched P3) |
|---|---|---|---|
| 0.1 | 0.297 | **0.038** | 0.318 |
| 0.3 | 0.381 | **0.087** | 0.375 |
| 0.5 | 0.413 | **0.145** | 0.410 |
| 0.7 | 0.436 | **0.218** | 0.432 |
| 0.9 | 0.453 | **0.297** | 0.447 |

## Findings

1. **Normalization measurably, substantially hurts** -- not a mixed result.
   8x worse accuracy at tau=0.1 (0.038 vs 0.297), consistent with the 9.6x
   held-out perplexity blowup. Best explanation (not proven, but consistent
   with all evidence): the backbone's downstream layers adapted over the
   first 8k steps to the *unnormalized* embedding's input-scale
   distribution; switching the runtime formula at resume time abruptly
   shifts that distribution (the normalized projection divides the tau=0
   case by `sqrt(30522)~175`), and 8k more steps was not enough to
   re-adapt. This result does NOT rule out normalization helping if trained
   from scratch with it from step 0 -- only that switching formulas
   mid-training, as tested here, is harmful.
2. **Plain shared-linear closed the gap with MLP entirely by 16k.** At 8k it
   was worse than MLP at every tau tested (see
   `blockflow_p5_time_bin_results.md`); by 16k it is statistically tied with
   the step-matched MLP baseline, and marginally ahead at tau=0.7-0.9. The
   original 8k gap looks like ordinary "earlier in training," not a
   structural deficiency in the shared-linear representation.

## Decision

Continuing the normalized variant is not justified by this evidence.
Plain shared-linear's trajectory now looks healthy and comparable to the
MLP baseline at a matched step count -- continuing it to 24k is justified
and was approved. The normalized checkpoint and logs are preserved
(`blockflow_p5_armC_normalized_8kto16k/`) in case a from-scratch normalized
run is of interest later; it is not being pursued further now.
