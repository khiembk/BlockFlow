# P12a: diagnosing the 32-Euler-step regression (early vs. late trajectory)

## Objective

`docs/larger_steps_worst.md` found that `uniform_physical` beats the
`flm_decoding_error` default at the standard 16-step eval budget but
regresses sharply at 32 steps, and *speculated* the cause was repeated
near-`tau=1` network conditioning in the late/saturated region. This task
tests that speculation directly, on the frozen 150M ba120000 checkpoint,
without retraining or changing the solver/conditioning.

## 1. The four grids

A 2x2 factorial crossing the early (`t <= 0.875`) and late (`t >= 0.875`)
portions of the existing 16-step ("A") and 32-step ("B") uniform-physical
grids:

```python
A = [i / 16 for i in range(17)]
B = [i / 32 for i in range(33)]
C = sorted(A + [29 / 32, 31 / 32])                       # early=A, late=B
D = [t for t in B if t not in (29 / 32, 31 / 32)]        # early=B, late=A
```

| Grid | Steps through t=0.875 | Steps from t=0.875 to 1 | Total steps (NFE/round) |
|---|---|---|---|
| A: uniform16 | 14 | 2 | 16 |
| B: uniform32 | 28 | 4 | 32 |
| C: early16_late32 | 14 (= A) | 4 (= B) | 18 |
| D: early32_late16 | 28 (= B) | 2 (= A) | 30 |

Implementation (`src/denoiser/setflow.py`): a new module-level
`_build_time_grid()` helper constructs these grids and derives
`u_grid = TimeReparam.t_to_tau(t_grid)` exactly as `"uniform_physical"`
already does -- no change to the solver, conditioning, velocity, or final
softmax/argmax. `_solve_candidates`/`generate` now derive the **effective**
step count from `len(t_grid) - 1` rather than trusting the caller's
`num_flow_steps`, since C/D are fixed-shape regardless of what's requested
(`generate()`'s NFE accounting was updated to match). Exposed via
`--time-schedule early16_late32` / `early32_late16` on
`scripts/eval/generate_samples_setflow.py`.

**Verification** (`tests/test_p12a_time_grids.py`, 8 tests, all passing):
grid lengths (17/33/19/31), endpoints (0 and 1), strict monotonicity, C's
early region exactly equals A's and C's late region exactly equals B's
(and symmetrically for D), the 14/2, 28/4, 14/4, 28/2 step-count split at
t=0.875, and -- structurally, for every schedule -- that the final grid
point (t=1) is never read as a `network_time` query (the solver loop
returns `q` on its last iteration before reaching it). Existing
`tests/test_setflow.py` (9 tests) and `tests/test_time_reparam.py` (6
tests) still pass unmodified.

Smoke-tested both new schedules end-to-end on the real ba120000 checkpoint
before the full run: correct resolved `num_flow_steps` (18/30), NFE scaled
proportionally, plausible (non-garbage) decoded text.

## 2. Protocol and A/B reuse

Checkpoint: `ep8-ba120000-rank0.pt` (mtime `1797622544.1670635`), same
resolved config (`.hydra/config.yaml`), 150 samples, base seed 1234 (seeds
1234-1383), `ranked_first_hitting_grid` planner, greedy argmax commitment,
length 128. GenPPL via the FLM-compatible protocol (GPT-2-large, max length
128, `scripts/eval/compute_gen_ppl_flm.py`); MAUVE via
`scripts/eval/robust_mauve_bootstrap.py` against the same 150-row packed-
LM1B reference (5 bootstrap subsets, same reference seed) used throughout
P9/P11.

**A and B were reused without rerunning**, after verifying their saved
metadata matches this protocol exactly:

```json
// A (16-step uniform_physical, live watcher)
"checkpoint_path": ".../ep8-ba120000-rank0.pt", "checkpoint_mtime": 1797622544.167...,
"num_samples_requested": 150, "base_seed": 1234, "planner": "ranked_first_hitting_grid",
"time_schedule": "uniform_physical", "num_flow_steps": 16

// B (32-step uniform_physical, prior ablation)
"checkpoint_path": ".../ep8-ba120000-rank0.pt", "checkpoint_mtime": 1797622544.167...,
"num_samples_requested": 150, "base_seed": 1234, "planner": "ranked_first_hitting_grid",
"time_schedule": "uniform_physical", "num_flow_steps": 32
```

Identical `checkpoint_mtime` on both confirms it's the exact same frozen
checkpoint file in both cases. C and D were generated fresh with the same
settings (`--base-seed 1234 --num-samples 150`, no `--num-flow-steps`
override possible since it's ignored for these schedules). All four
schedules' raw samples/metadata are preserved in their original locations
(`.../eval/step_0120000/samples.json` for A,
`.../time_schedule_ablation_ba120000_32steps/samples_uniform_physical.json`
for B, `.../p12a_grid_diagnostic_ba120000/samples_early{16_late32,32_late16}.json`
for C/D).

## 3. Results

| Run | Steps | GenPPL | Entropy (ratio) | MAUVE | Mean NFE |
|---|---|---|---|---|---|
| A: uniform16 | 16 | **102.88** | 4.2656 (0.8791) | **0.9332 +/- 0.0489** | 1363.3 |
| B: uniform32 | 32 | 166.12 | 4.2805 (0.8822) | 0.4755 +/- 0.1340 | 2726.6 |
| C: early16_late32 | 18 | **178.93** | 4.3025 (0.8868) | **0.3822 +/- 0.1828** | 1533.7 |
| D: early32_late16 | 30 | **107.35** | 4.2666 (0.8793) | **0.9157 +/- 0.0316** | 2556.2 |

(Mean NFE scales with step count as expected: C's 18 steps vs. A's 16 gives
1533.7/1363.3 = 1.125x NFE, exactly matching 18/16=1.125; D's 30 steps vs.
B's 32 gives 2556.2/2726.6 = 0.9375x NFE, exactly matching 30/32=0.9375 --
confirms the effective-step-count resolution is working correctly.)

## 4. Diagnosis

**C worsens (178.93, worse than B itself) and D improves (107.35, nearly
matching A): clean, decisive evidence that the late-time region (t in
[0.875, 1]) is the major driver of the 32-step regression, not the early
trajectory.**

Specifically:
- **A vs. D** (late grid held fixed at A's 2-step version; early grid
  varies A's 14 steps vs. B's 28): GenPPL 102.88 -> 107.35, MAUVE 0.9332 ->
  0.9157. A modest degradation from quadrupling the early-region step
  density, but nowhere near B's collapse.
- **C vs. B** (late grid held fixed at B's 4-step version; early grid
  varies A's 14 steps vs. B's 28): GenPPL 178.93 vs. 166.12, MAUVE 0.3822
  vs. 0.4755. C is *worse* than B despite having fewer early steps (14 vs.
  28) -- the opposite of what a simple "more noisy early steps compound
  more damage" story would predict. This is the explicit counter-evidence
  the task asked not to pre-judge: whatever is wrong with the late grid
  interacts badly with a *sparser* early trajectory, not just with more of
  it.
- **A vs. C** (early grid held fixed at A's 14 steps; late grid varies A's
  2 steps vs. B's 4): GenPPL 102.88 -> 178.93, MAUVE 0.9332 -> 0.3822. The
  single largest swing in the whole experiment, from changing only the
  late grid.
- **D vs. B** (early grid held fixed at B's 28 steps; late grid varies B's
  4 steps vs. A's 2): GenPPL 166.12 -> 107.35, MAUVE 0.4755 -> 0.9157.
  Swapping in A's shorter late grid while keeping B's dense early grid
  **nearly fully recovers A's performance**.

Per the task's own classification: this matches "C worsens and D improves:
evidence for late-time refinement as a major cause" cleanly -- and rules
out "both C and D worse than A" (D is not meaningfully worse than A) and
"both stay good despite B being bad" (C is clearly bad).

### What this does and does not establish

This localizes the regression to the **late-time region's grid density**
(4 steps vs. 2 steps in `t in [0.875, 1]`), not to early-region noise
accumulation. It does **not** by itself confirm the originally-speculated
mechanism (repeated near-`tau=1` conditioning mismatch) -- the C vs. B
comparison above shows the interaction between regions is more complex
than "more saturated-tau queries = proportionally worse": C has the *same*
late grid as B (identical 4 late steps, identical saturated-tau values)
but comes out worse, which the "just count the saturated steps" story does
not explain by itself. The dense late grid is clearly the enabling
condition, but a complete mechanistic account would need to explain why
pairing it with a *sparser* early grid (C) is worse than pairing it with a
*denser* one (B) -- plausibly something about how `z`'s state entering the
late region differs between a 14-step and a 28-step early trajectory
interacting with the late grid's repeated near-saturation queries, but this
diagnostic does not isolate that further interaction.

### Qualitative samples

First 3 generations from each of C and D (same seeds 1234-1236):

**C (early16_late32, 18 steps):**
1. "again - giving she the opportunity that same day, and getting ready for a possible comeback in addition, russian and the group in two countries are investing in insurance along..."
2. "it would take months to pay medical bills money because because " the cost, " it not figures " ) it the test is published in two journal ko letters - friday..."
3. "of rules or keep house prices! over the years. meanwhile, 40 game - goers will for the rest year 2008 - year receive a dvd release the game into the wild don t t click..."

**D (early32_late16, 30 steps):**
1. "again - giving she the opportunity that same day, a program director for human rights watch, said that more details of the group in the web site would be known along..."
2. "it would take months to pay medical bills money because of " the costs, " premiums. " it article 2 incorrectly described that china as sneering its united national sovereignty..."
3. "of dollars or more house prices annually over the next five years. the fourth - seeded russian will seeded in either second or no american or a. the incident ended late tuesday night..."

D's samples are visibly more grammatical and locally coherent than C's
(matching the quantitative gap) -- C shows more garbled fragments ("the
cost, " it not figures " )", "don t t click") while D reads as closer to
fluent news-style text, consistent with A.

## 5. Limitations

- **N=150 per arm.** MAUVE in particular has wide bootstrap std at the
  bad end (C: 0.1828, B: 0.1340) -- do not over-interpret the exact point
  estimates, only the large, consistent direction of the swings (>0.5 MAUVE
  points between best and worst arms, far outside any single arm's std).
- **Single checkpoint (ba120000).** Not verified whether the same early/
  late split holds at other checkpoints or training stages.
- **No fixed-noise replay performed.** The task's optional step 3
  diagnostic (replaying identical clean contexts and Gaussian noise across
  schedules, logging `z`/`q` divergence at the shared t=0.875 boundary) was
  not run -- the per-sample greedy argmax commitment means upstream token
  differences between schedules can diverge the generated text from the
  very first candidate window, so the quantitative gap here could in
  principle be partly confounded by early token-commit differences rather
  than purely the late-grid trajectory, though the qualitative samples
  (same opening tokens across C/D for samples 1-2) suggest this confound is
  limited in practice.
- **No mechanistic confirmation of *why* C < B.** As noted in Sec 4, the
  interaction between a sparse early grid and the dense late grid remains
  unexplained by this diagnostic alone.
- **Not promoting any new default.** Per the task's explicit instruction,
  no schedule change is made based on this result, and P12 (mixed
  schedule) is not started here.
