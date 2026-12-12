# P5 decision: should the shared-linear run continue to 24k?

Synthesizes `docs/blockflow_p5_8k_audit.md`, `docs/blockflow_p5_scale_diagnostic.md`
(including its appended normalization-ablation section),
`docs/blockflow_p5_time_bin_results.md`, and `docs/blockflow_p5_sampling_results.md`.
All numbers below are re-quoted from those docs, which were each independently
re-verified against real files/checkpoints/test runs before being committed
(not re-derived here). No training was run as part of producing this doc.

## P0 / P1 / P2 status

| phase | status | doc |
|---|---|---|
| P0 audit | **completed** | `blockflow_p5_8k_audit.md` |
| P0 scale diagnostic | **completed** | `blockflow_p5_scale_diagnostic.md` |
| P0 time-bin diagnostic | **completed** | `blockflow_p5_time_bin_results.md` |
| P1 sampling-sensitivity + oracle/self-prefix | **completed** | `blockflow_p5_sampling_results.md` |
| P1 normalization ablation (code + tests) | **completed, UNTRAINED** | `blockflow_p5_scale_diagnostic.md` (appended section) |
| P2 training continuation (8k->24k, plain or normalized) | **not run — blocked on this decision + explicit approval** | n/a |

## The real numbers, pulled together

| | P3 MLP, 8k (step-matched) | P4 shared_linear, 8k |
|---|---|---|
| parameters | 31.54M | **23.7M** (confound, not parameter-matched) |
| entropy@commit | 10.06 nats | 9.965 nats |
| gen_ppl | 8980 | 9264.8 |
| MAUVE (N=100, screening only) | 0.0043 | 0.00407 |
| time-bin top-1 acc, tau=0.1 | 0.184 | 0.133 |
| time-bin top-1 acc, tau=0.9 | 0.361 | 0.302 |
| oracle-prefix one-block acc | 1.25% (near-zero) | 0.0% |
| active/clean embedding RMS ratio | 2.6-18.5x | 47.8x (tau=0) -> 6.4x (tau=0.99) |
| 16/32/64-step generation quality | n/a (not re-run) | flat, no improvement with more Euler steps |

## Interpretation

1. **Both models are still essentially non-functional at 8k.** The oracle-prefix
   diagnostic is the clearest evidence: even given the TRUE clean prefix,
   one-block accuracy is 0.0% (shared-linear) and 1.25% (MLP) — both near the
   random floor. Neither model has "arrived" yet at this step count; this
   comparison is happening early in both trajectories, not at a point where
   either representation has converged.
2. **Shared-linear is nonetheless measurably, consistently worse than the
   step-matched MLP baseline** — not statistically noisy, not a mixed
   tradeoff, but worse at every single tau bin tested (5/5), by the same
   roughly-5-6-percentage-point absolute margin throughout. This does NOT
   meet P5's own stated gate condition for continuing to 24k ("improving
   time-bin accuracy" or "comparable to the matched baseline").
3. **The gap has two plausible, already-measured explanations, both
   "correctable" in character rather than evidence of a fundamentally
   broken approach:**
   - A real ~24% parameter deficit (23.7M vs 31.54M) from removing the MLP's
     extra nonlinear layer — part of the gap could simply be "fewer total
     parameters have seen less gradient signal so far," independent of which
     embedding scheme is used.
   - A real, persistent active/clean embedding-scale imbalance, several
     times larger than the MLP's own internal imbalance at the identical
     step count (47.8x/6.4x vs 2.6-18.5x). This is the exact condition P5's
     own section 5 specified as justification for building the
     scale-normalization ablation — and that condition is met.
4. **Increasing Euler integration resolution (16->64 steps) does nothing**
   — rules out sampling/discretization error as the explanation for the weak
   8k generations, for either model at this stage. The bottleneck is in the
   representation/training stage, not the solver.
5. **The normalization ablation is now built, tested (21/21 new tests, 161
   total suite passes, zero regressions), and proven numerically correct and
   stable** — but it has never been trained. Nothing in this phase's work
   shows it *would* close the measured gap; it only shows the code is safe to
   try.

## Recommendation

**(b) — investigate normalization before committing to a full 24k run of
either variant, and do not auto-launch anything.**

Reasoning: plain shared-linear does not currently meet P5's own continuation
gate (the time-bin evidence is uniformly negative, not "comparable" or
"improving"). But the measured evidence also doesn't support writing off the
approach — the gap is explained by two concrete, already-diagnosed,
plausibly-correctable factors (param count, embedding scale), not by any
sign of a fundamentally broken implementation (training is stable, no
NaN/instability anywhere across any diagnostic, loss decreases normally).
Un-gating a full 24k run of *either* variant on the current evidence alone
would be spending the whole remaining budget on an untested bet in either
direction.

**Concrete next action, pending your explicit approval (not started):** a
short, cheap continuation from the existing 8k checkpoint — e.g. a matched
4k-8k-step extension comparing plain `shared_linear` (resume as-is) against
`shared_linear_normalized` (same weights, same checkpoint, new runtime
formula only) on the same time-bin diagnostic used here — would directly
test whether normalization closes the gap, at a small fraction of the cost
of a blind full 24k run. This is explicitly NOT started; it requires your
go-ahead, and a decision between this option vs. simply continuing plain
shared-linear to 24k as originally planned before P5 began, vs. stopping
shared-linear entirely and keeping the MLP baseline as the reference model.

## Remaining uncertainty

- Whether the measured gap is actually caused by scale/param-count (correlation
  shown, causation not isolated — no ablation holding one variable fixed has
  been trained yet).
- Whether either model's trajectory would look different by 16k-24k; P3's own
  MLP arm showed most of its real improvement between 16k and 24k, not by 8k,
  so an 8k-only snapshot may understate both models' eventual trajectories.
- The revelation-round grouping requested by the time-bin diagnostic spec
  was not applicable in the teacher-forced-only evaluation setup used (no
  "rounds" exist outside free-running generation) — noted as a real gap in
  this diagnostic's coverage, not filled in.
