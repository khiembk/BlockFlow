# P12b: re-evaluating the original FLM inference schedule at more Euler steps

## Objective

P12/P12a studied `uniform_physical` and a mix of it with the original FLM
schedule. This separate experiment asks the simpler question the other two
didn't directly answer: **does the original, unmodified `flm_decoding_error`
schedule itself benefit from more Euler steps**, and does that differ from
`uniform_physical`'s own (sharply negative) response to more steps? No
retraining, no new schedule, no changes to the solver -- this uses the
pre-existing `flm_decoding_error` branch exactly as it has always existed.

`tau_n = n/N`, `t_n = tau^{-1}(tau_n)` for `n = 0..N`: uniform in decoding
progress (task difficulty), not uniform in physical time -- the original
convention this model has used for `--time-schedule flm_decoding_error`
since it was first implemented, unchanged by P12a or P12.

## 1. Verification (no code changes needed)

`flm_decoding_error` is an existing, untouched branch of
`SetFlow._build_time_grid`. Verified directly (not assumed) before running
anything:

```
N=16: endpoints 0/1, strictly increasing, max used t=0.851137 < 1.0
N=32: endpoints 0/1, strictly increasing, max used t=0.858431 < 1.0
N=64: endpoints 0/1, strictly increasing, max used t=0.864339 < 1.0
```

The terminal physical time `t=1` (the singular point where the Euler
velocity's `1/(1-t)` denominator would blow up) is never queried as a
`network_time` conditioning value at any step count -- by construction of
the existing solver loop (`SetFlow._solve_candidates` returns `q` on its
last iteration before ever indexing the final grid point), covered by the
pre-existing `tests/test_time_reparam.py::test_euler_schedule_never_reaches_t_equals_one_before_last_step`
and re-confirmed here for N=16/32/64 specifically. Notably, under
`flm_decoding_error` the max queried `t` stays around 0.85-0.86 even at
N=64 (vs. `uniform_physical`'s max queried `t` climbing toward ~0.94-0.97)
-- FLM's tau-uniform spacing never needs to approach t=1 closely, since
the alpha(t,V) curve has already saturated well before that point.

## 2. Protocol and reuse

Same checkpoint (`ep8-ba120000-rank0.pt`, mtime `1797622544.1670635`) and
resolved config as every other P11/P12/P12a evaluation; 150 samples per
arm, base seed 1234 (seeds 1234-1383), `ranked_first_hitting_grid`
planner, length 128, greedy argmax commit.

**The 32-step arm was reused, not rerun**, after verifying its saved
metadata matches this protocol exactly (same checkpoint/mtime, 150
samples, base_seed 1234, planner, `time_schedule=flm_decoding_error`,
`num_flow_steps=32`) -- it was already generated during the P12a
32-step-vs-16-step probe (`docs/larger_steps_worst.md`). Only the 16-step
and 64-step arms were generated fresh (300 new samples total, under the
450-sample budget), saved to a new `p12b_original_flm_ba120000/`
directory, run on GPU1 while GPU0 hosted an unrelated final-checkpoint
evaluation -- the ongoing P11 training run had already completed before
this experiment started, so nothing here competed with or interrupted
training.

## 3. Results

| Schedule | Steps | GenPPL | Entropy (ratio) | MAUVE | Repeat-4 | Mean NFE |
|---|---|---|---|---|---|---|
| Uniform physical (existing) | 16 | **102.88** | 4.2656 (0.8791) | **0.9332 +/- 0.0489** | 0.0010 | 1363.3 |
| Original FLM | 16 | 137.74 | 4.3057 (0.8874) | 0.8519 +/- 0.0714 | 0.0001 | 1363.3 |
| Original FLM | 32 | 135.28 | 4.2815 (0.8824) | 0.8066 +/- 0.0131 | -- | 2726.6 |
| Original FLM | 64 | **125.98** | 4.2754 (0.8811) | 0.7095 +/- 0.0867 | 0.0005 | 5453.2 |

(The 32-step arm's repeat-4 was not separately recorded at the time it was
generated during P12a; not recomputed here to avoid touching that file,
per the reuse-don't-rerun instruction -- available from its own
`samples_flm_decoding_error.json` if needed later.)

### Final queried physical time and tau

| Schedule | Steps | Final queried t | Final queried tau |
|---|---|---|---|
| Original FLM | 16 | 0.8511 | 0.9375 |
| Original FLM | 32 | 0.8584 | 0.9688 |
| Original FLM | 64 | 0.8643 | 0.9844 |

Unlike `uniform_physical` (whose final queried tau is already at or very
near 1.0 by 16 steps, and gets MORE repeated near-saturation queries as
steps increase -- see `docs/euler_grid_regression_diagnostic.md`), FLM's
final commit step is queried at a tau that only slowly approaches 1 as
steps increase (0.9375 -> 0.9688 -> 0.9844) and never actually reaches
full saturation in this range. This structural difference -- FLM spreads
its steps so the LAST one is always still slightly short of full
confidence, regardless of step count -- is a plausible reason the two
schedules respond so differently to more steps.

## 4. Diagnosis: does original FLM improve with more steps?

**Yes, on GenPPL -- the opposite of `uniform_physical`.**

- **GenPPL improves monotonically with more FLM steps**: 137.74 -> 135.28
  -> 125.98 (16 -> 32 -> 64). A real, if modest, quality gain from
  spending more compute, at exactly the kind of NFE scaling where
  `uniform_physical` instead collapsed (102.88 -> 166.12 at just 32
  steps, see `docs/larger_steps_worst.md`/`docs/euler_grid_regression_diagnostic.md`).
- **But MAUVE gets steadily WORSE with more FLM steps**: 0.8519 -> 0.8066
  -> 0.7095. This is a genuine divergence between the two quality signals
  under this schedule -- GenPPL (an external LM's view of local fluency)
  and MAUVE (a distributional-similarity view) disagree on direction as
  FLM step count grows. Under `uniform_physical`, by contrast, GenPPL and
  MAUVE moved in the SAME (negative) direction together at 32 steps, so
  this decoupling is specific to the FLM schedule, not a general property
  of adding more steps.
- **Entropy is roughly flat and slightly declining** (0.8874 -> 0.8824 ->
  0.8811 ratio) -- consistent with the model becoming marginally more
  "decisive"/less diffuse as it's given more refinement budget under this
  schedule, which tracks the GenPPL improvement more than the MAUVE
  decline.
- At every step count tested, `uniform_physical` at 16 steps alone
  (102.88 GenPPL, 0.9332 MAUVE) still beats every original-FLM arm on both
  metrics simultaneously -- FLM improving with steps narrows but does not
  close the gap to `uniform_physical`'s existing 16-step result within
  the range tested (16-64 steps).

### Quality vs. computational cost

| Schedule | NFE | GenPPL | GenPPL per 1000 NFE |
|---|---|---|---|
| Uniform physical, 16 steps | 1363.3 | 102.88 | 75.5 |
| Original FLM, 16 steps | 1363.3 | 137.74 | 101.0 |
| Original FLM, 32 steps | 2726.6 | 135.28 | 49.6 |
| Original FLM, 64 steps | 5453.2 | 125.98 | 23.1 |

At matched NFE (1363.3, 16 steps each), `uniform_physical` is both cheaper
in effect and better in quality than FLM -- FLM needs 4x the compute
(64 vs. 16 steps) just to close part of the GenPPL gap, and even then
doesn't fully close it, while its MAUVE keeps getting worse over that same
range. Spending more compute under FLM is a worse trade than simply using
`uniform_physical` at its existing, far cheaper, 16-step default.

### Grammar and coherence (qualitative)

First two generations (seeds 1234-1235), FLM at 16 vs. 64 steps:

- **16 steps**: "...the best thing is the group in the web, then post
  them along \" it. \" ( ap ) these are good then action. on tuesd..." --
  reads similarly to the mixed-schedule arms from P12 (A/B/C also used
  FLM-adjacent placement and showed comparable garbling), with an
  incomplete final clause ("on tuesd").
- **64 steps**: "...the best thing is the group in the web, then post
  them along \" it. \" ( ap ) these are good then. but, tuesday i..." --
  marginally more complete sentence structure near the truncation point,
  consistent with the modest GenPPL improvement, but still noticeably
  less fluent than `uniform_physical`'s own samples at 16 steps (compare
  `sample_text/ba120000_uniform_physical_samples.md`).

## 5. Interpretation, per the task's own decision framework

The task asked: if original FLM improves with steps, prioritize further
schedule analysis; if both schedules deteriorate, investigate the learned
field/revelation mechanism instead. The actual result is **mixed, not
clean**: FLM's GenPPL improves (favoring "prioritize further schedule
analysis") while its MAUVE deteriorates (resembling the "both schedules
show problems" case, just along a different metric than `uniform_physical`'s
own regression). Taken together, this does **not** cleanly point to a pure
schedule-design fix as a path to closing the gap with `uniform_physical`
-- a schedule change that helps one text-quality signal while hurting
another is a weaker result than a schedule that helps both. Given
`uniform_physical` at its existing cheap default already beats every FLM
variant tested here on both metrics simultaneously, the most actionable
conclusion is: **no change to the current default is warranted**, and if
further investigation is pursued, it should examine why GenPPL and MAUVE
diverge under FLM specifically (a question about what the model's
per-step predictions look like at high-tau FLM queries) rather than
simply trying still more FLM step counts.

## 6. Limitations

- **N=150 per arm -- screening estimates only**, per the task's own
  instruction. MAUVE's bootstrap std is wide at 64 steps (0.0867) and
  anomalously tight at 32 steps (0.0131, from the reused P12a run) --
  this asymmetry itself is a reason not to over-interpret the exact MAUVE
  trend, even though the direction (declining) is consistent across all
  three points.
- **Single checkpoint (ba120000).** Not tested on the final ba200000
  checkpoint or any other training stage.
- **No investigation of the GenPPL/MAUVE divergence mechanism** -- Sec 5
  flags it as the more interesting open question but doesn't pursue it
  further here, consistent with the task's explicit scope (report the
  comparison, don't chase a new investigation in the same task).
- **No new default changed, no retraining**, per the task's explicit
  instruction.
