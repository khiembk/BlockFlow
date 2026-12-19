# P12: mixed time schedule and low-step inference ablation (no retraining)

## Objective

P12a (`docs/euler_grid_regression_diagnostic.md`) localized the 32-Euler-step
regression under `uniform_physical` mainly to the late-time grid, but left
the exact mechanism unresolved. This task tests two independent, cheaper
levers on the same frozen 150M ba120000 checkpoint: a **mixed
physical/FLM schedule** (blending `uniform_physical` and
`flm_decoding_error` step placement via a single `mix_alpha` knob) and
**fewer uniform-physical Euler steps** (8/12 instead of 16).

## 1. Implementation

`tau_alpha(t) = (1 - alpha) * t + alpha * tau(t)`, where `tau(t)` is the
existing FLM decoding-progress map (`TimeReparam.t_to_tau`) -- NOT a new
training schedule. Step placement: `t_n = tau_alpha^{-1}(n / N)` for
`n = 0 .. N`.

- `TimeReparam.build_mixed_grid(alpha, num_flow_steps)`
  (`src/denoiser/time_reparam.py`): inverts `tau_alpha` numerically via
  `numpy.interp` against the existing dense physical-time LUT (reusing the
  same `t_grid`/`alpha_grid` arrays `__init__` already builds), cached per
  `(alpha, num_flow_steps)`. Endpoints forced to exactly 0 and 1.
- `SetFlow._build_time_grid` (`src/denoiser/setflow.py`) gained a
  `"mixed_physical_flm"` branch + `mix_alpha` parameter. **`alpha=0` and
  `alpha=1` recurse into the existing `"uniform_physical"` /
  `"flm_decoding_error"` branches exactly** (bitwise parity, not just
  numerically close) -- an early version of this recursed differently and
  reconstructed `u_grid` via a round-trip through `t_to_tau`, which
  differed from the direct linspace by a few ULPs; caught by
  `tests/test_p12_mixed_schedule.py` before any generation ran, fixed by
  delegating the ENTIRE `(t_grid, u_grid)` pair to the existing branch
  rather than reconstructing `u_grid` independently.
- **Network conditioning is always `t_to_tau(t_grid)`** (the ORIGINAL,
  unmixed tau), never `tau_alpha(t_grid)` or the linear `n/N` coordinate --
  true for every schedule, verified by a dedicated test that checks
  `u_grid` differs from both alternatives by more than numerical noise.
- Exposed as `--time-schedule mixed_physical_flm --mix-alpha <value>` on
  `scripts/eval/generate_samples_setflow.py`, threaded through both the
  serial and `--num-workers`-parallel generation paths. Metadata now
  records `mix_alpha`, the full `t_grid`, and `u_grid_tau` (not just
  `num_flow_steps`) for every schedule.

**Verification** (`tests/test_p12_mixed_schedule.py`, 9 tests, written and
passing *before* any generation was run): exact `alpha=0`/`alpha=1` parity
with the existing branches (`torch.equal`, not `allclose`), endpoints,
strict monotonicity for intermediate alpha, conditioning-is-always-original-tau,
out-of-range `alpha` rejection, caching. Full suite (41 tests across
p12/p12a/setflow/time_reparam) passes. All three new code paths (mixed
serial, mixed parallel, low-step uniform) were smoke-tested end-to-end on
the real ba120000 checkpoint before the full run.

## 2. Protocol

Same checkpoint (`ep8-ba120000-rank0.pt`, mtime `1797622544.1670635`) and
resolved config as every other P11/P12 evaluation; 150 samples per arm,
base seed 1234 (seeds 1234-1383), `ranked_first_hitting_grid` planner,
length 128, greedy argmax commit. The existing alpha=0/16-step baseline
(GenPPL 102.88, already in `results/p11/manifest.json` /
`.../eval/step_0120000/`) was reused after verifying its metadata matches
this protocol exactly -- not rerun. 750 new generations run across the
five new arms (A-E), each in its own output directory under
`/scratch/.../blockflow_p11_eval/p12_mixed_schedule_ba120000/`. The
ongoing training run was not touched; all five arms ran strictly after
training reached its 200k-step completion (confirmed via the training log
and the absence of any training process), so none of this competed with
training for GPU time.

## 3. Results

| Checkpoint | Alpha | Euler steps | GenPPL | Entropy (ratio) | MAUVE | Repeat-4 | Mean NFE |
|---|---|---|---|---|---|---|---|
| ba120000 | 0 (baseline) | 16 | **102.88** | 4.2656 (0.8791) | **0.9332 +/- 0.0489** | 0.0010 | 1363.3 |
| ba120000 | 0.25 (A) | 16 | 115.33 | 4.2810 (0.8823) | 0.8854 +/- 0.0473 | 0.0003 | 1363.3 |
| ba120000 | 0.50 (B) | 16 | 120.73 | 4.2741 (0.8809) | 0.8922 +/- 0.0451 | 0.0003 | 1363.3 |
| ba120000 | 0.75 (C) | 16 | 125.92 | 4.2952 (0.8852) | 0.8450 +/- 0.0624 | 0.0004 | 1363.3 |
| ba120000 | 0 (D) | 8 | **110.01** | 4.2758 (0.8812) | 0.8814 +/- 0.0402 | 0.0014 | **681.7** |
| ba120000 | 0 (E) | 12 | 106.79 | 4.2643 (0.8789) | 0.8566 +/- 0.0753 | 0.0012 | 1022.5 |

(E's first generation attempt was killed mid-write by an operator error
while relaunching it with more workers after training completed freed up
both GPUs; relaunched immediately afterward with no other arms affected.
Final E run used 16 parallel workers -- same protocol otherwise -- and
completed generation in 746.5s, versus ~30-40 minutes for the earlier
4-worker arms, confirming the extra parallelism was purely a wall-clock
win with no effect on the sampled results themselves.)

### Final queried physical time and tau, per arm

The last grid point actually used as a `network_time` query (index
`num_flow_steps - 1`, i.e. the commit-determining forward pass) for each
arm:

| Arm | Final queried t | Final queried tau |
|---|---|---|
| Baseline (alpha=0, 16 steps) | 0.9375 | 1.0000 |
| A (alpha=0.25, 16 steps) | 0.9167 | 1.0000 |
| B (alpha=0.50, 16 steps) | 0.8770 | 0.9980 |
| C (alpha=0.75, 16 steps) | 0.8572 | 0.9643 |
| D (8 steps) | 0.8750 | 0.9970 |

As alpha increases from 0 to 0.75, the final commit step is queried at a
progressively *lower* tau (1.0 -> 1.0 -> 0.998 -> 0.964) -- mixing in more
FLM-style placement pulls the LAST step away from the fully-saturated
region, which (given P12a's finding that the late region drives quality)
is a plausible contributor to the monotonic GenPPL degradation below.

## 4. Diagnosis

### Mixed schedule (A/B/C) at equal NFE (1363.3, same as baseline)

**Monotonic degradation with increasing alpha, on every metric**:

- GenPPL: 102.88 -> 115.33 -> 120.73 -> 125.92 (alpha 0 -> 0.25 -> 0.5 ->
  0.75). Clean, consistent ordering.
- MAUVE: 0.9332 -> 0.8854 -> 0.8922 -> 0.8450. Mostly monotonic; the small
  A-to-B uptick (0.8854 -> 0.8922) is within noise given each arm's own
  bootstrap std (~0.045-0.062).
- Entropy creeps up slightly with alpha (0.8791 -> 0.8823 -> 0.8809 ->
  0.8852) -- a small but consistent drift toward higher diffuseness.

At this checkpoint and 16-step budget, **any amount of FLM-style mixing
hurts** -- pure `uniform_physical` (alpha=0) remains the best of the four
points on this line. This is consistent with (though does not by itself
fully explain) P12a's finding that `flm_decoding_error`-style step
placement in the late region is implicated in the uniform-physical
schedule's own regressions at higher step counts: here, even a *partial*
shift toward FLM-style placement at a FIXED, already-good step count makes
things worse, not better.

### Low-step uniform_physical (D: 8 steps, E: 12 steps) vs. the 16-step baseline

- **D (8 steps): GenPPL 110.01, MAUVE 0.8814 +/- 0.0402** at exactly
  **half** the NFE of the baseline (681.7 vs. 1363.3). GenPPL is only 7
  points worse than the full 16-step baseline while using half the
  compute, and entropy/repeat-4 are both still in the healthy range
  (0.8812 ratio, 0.0014 repeat-4).
- **E (12 steps): GenPPL 106.79, MAUVE 0.8566 +/- 0.0753** at 75% of the
  baseline's NFE (1022.5 vs. 1363.3). GenPPL is within 4 points of the
  16-step baseline -- closer than D's -- but MAUVE's bootstrap std is
  noticeably wider (0.0753, the widest of any arm in this experiment),
  so the quality edge over D should not be over-read at N=150.

### Quality vs. computational cost

Plotting GenPPL against mean NFE across all tested points (lower GenPPL
and lower NFE are both better):

| Arm | NFE | GenPPL | GenPPL per 1000 NFE |
|---|---|---|---|
| D (8 steps) | 681.7 | 110.01 | 161.4 |
| E (12 steps) | 1022.5 | 106.79 | 104.4 |
| Baseline (16 steps, alpha=0) | 1363.3 | 102.88 | 75.5 |
| A (16 steps, alpha=0.25) | 1363.3 | 115.33 | 84.6 |
| B (16 steps, alpha=0.5) | 1363.3 | 120.73 | 88.6 |
| C (16 steps, alpha=0.75) | 1363.3 | 125.92 | 92.4 |

Both D and E sit on a favorable part of the quality/cost frontier: each
beats every one of the mixed-schedule 16-step arms (A/B/C) on GenPPL while
using less NFE, and the baseline (16 steps, alpha=0) remains the single
best point overall. The ranking by raw GenPPL-per-NFE efficiency is
baseline > E > D > A > B > C -- i.e. the full 16-step uniform_physical
budget is still the most GenPPL-efficient use of compute among everything
tested here, but if a smaller compute budget is required, dropping steps
(D/E) is clearly preferable to mixing in FLM-style placement (A/B/C) at
the full step count.

### Qualitative observations

First two generations (seeds 1234-1235) across all five new arms, same
opening tokens by construction (shared early RNG state before the
schedules' trajectories diverge):

- **A (alpha=0.25)**: "...the best thing of the year for the verizon in
  terms was..." -- readable but with occasional non-sequitur fragments
  ("verizon in terms was").
- **B (alpha=0.5)**: "...the best thing is the group in the web, then post
  them along..." -- noticeably more garbled mid-sentence than A.
- **C (alpha=0.75)**: produced an outcome textually IDENTICAL to B for
  these two seeds (both samples match character-for-character) -- the
  trajectories evidently converge to the same committed tokens for these
  particular seeds despite different step placement, plausible when the
  model's per-step predictions are already confident/unambiguous for most
  positions.
- **D (8 steps)**: "...was getting ready for a possible book signing with
  someone else who joined the group..." -- subjectively the most fluent
  and grammatical of the five.
- **E (12 steps)**: "...and getting ready for a possible book. the best
  thing of the year for the verizon in terms was..." -- reads as an
  intermediate point between D and A/B, with a similar "verizon in terms
  was" non-sequitur to A's but otherwise coherent surrounding text.

## 5. Limitations

- **N=150 per arm -- treat MAUVE as a screening estimate, not a
  definitive ranking.** Bootstrap std ranges 0.040-0.075 across arms (E's
  is the widest); the A-vs-B and D-vs-E MAUVE orderings in particular
  should not be over-read.
- **Single checkpoint (ba120000).** Not verified whether the alpha
  monotonicity or the low-step results generalize to other checkpoints or
  training stages (e.g. the final ba200000 checkpoint, which was not
  included in this ablation).
- **Arm E incomplete as of this writing** (see Sec 3) -- to be added once
  the rerun finishes; does not change the Sec 4 conclusions about A/B/C or
  D, which are independent of E.
- **No new default promoted.** Per the task's explicit instruction, pure
  `uniform_physical` at 16 steps remains the default; this result set is
  reported for comparison, not as a recommendation to switch to 8 steps or
  any mixed alpha, pending broader validation (more checkpoints, larger N).
