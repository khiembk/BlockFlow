# P14i Phase C — Correcting the planner diagnostics and testing stronger position bias

**Status: COMPLETE.** All parts below reflect final, measured results.

## Summary

Phase A's position-bias alpha selection rested on a "native schedule
reference" (`scripts/eval/p14i_native_schedule_reference.py`) that was never
actually native: it loaded `outputs/p14g/mlp/policy_step600.pt` — an
already-TRAINED adaptive policy checkpoint — and replayed it through
`run_local_adaptive_episode` (`H=85`, `W=16`), not the generator's own
`ranked_first_hitting_grid` planner (`SetFlow.generate()`, no `H`/`W` caps at
all). Separately, both that script and `scripts/eval/p14i_schedule_simulator.py`
counted a "frontier hit" via `all(mask)` (full-window commitment) rather than
whether the frontier position itself (`E[0]`/`min(U)`) was committed
(`bool(mask[0])`) — a different, misleadingly-named metric.

This phase fixes both bugs with a true, schedule-only (no Euler solve)
reimplementation of the native planner, corrects the frontier-hit metric
everywhere it is computed, reruns the 100k-schedule simulation for native and
all 4 alphas, and extends the position-bias experiment with 2 stronger,
untrained arms (alpha=0.30, 0.50). **Evaluation only** — frozen generator and
policies throughout, no training, no reward changes. Phase A's text-generation
results for native/step0/Arms A/B are **unaffected and reused verbatim** —
only the schedule-statistics diagnostic and its alpha-selection rationale
were wrong.

## Part 1 — True native-schedule reference (schedule-only, no Euler solve)

### Mechanism

`SetFlow.generate()`'s `ranked_first_hitting_grid` planner is fully
separable from the Euler solve:

```python
torch.manual_seed(schedule_seed)
T = model.order_schedule.compute_first_hitting_times(
    batch_size=1, length=model.length, device=device, dtype=torch.float64
)[0]
ranked = sorted(range(1, model.length), key=lambda i: (-float(T[i]), i))  # BOS excluded, tie -> ascending index
bin_id = (model.order_grid_steps * (1.0 - T)).floor().long().clamp(0, model.order_grid_steps - 1)
groups = plan_ranked_first_hitting_grid(ranked, bin_id, model.max_window)  # imported verbatim from setflow_order.py
```

`model.order_schedule.compute_first_hitting_times` draws i.i.d.
`Exponential(1)` noise through a closed-form `StaggeredNoise` transform — no
backbone/network forward pass. `plan_ranked_first_hitting_grid` is pure index
arithmetic, imported directly from `src/denoiser/setflow_order.py` (never
reimplemented).

New shared module `scripts/eval/p14i_c_schedule_metrics.py` provides
`frontier_hit`/`offsets_from_frontier`/`full_window_commit_hit`, used by both
`p14i_native_schedule_reference.py` (rewritten in place) and
`p14i_schedule_simulator.py` (edited in place).

### Resolved checkpoint config (logged, not assumed)

Checkpoint: `setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt`
(sha256 `f58225dcd4b02820870e26a2683c8ea572c065c65c758884ebabaeb941d23bf0`,
loaded with `expected_batch=130000`, verified).

| field | value |
|---|---|
| `length` | 128 |
| `desired_window` | 4 |
| `max_window` | 8 |
| `order_grid_steps` | 128 |
| `num_flow_steps` | 16 |

### Verification against the real generator (hard gate)

8 fixed seeds (base seed 2815860), monkeypatching
`src.denoiser.setflow.plan_ranked_first_hitting_grid` with a tracing wrapper
around a real `model.generate(planner="ranked_first_hitting_grid", ...)` call
to capture its actual internal groups, compared against the schedule-only
reimplementation for the identical seed:

| seed | groups_match | nfe_match | rounds_match | real rounds | real nfe |
|---|---|---|---|---|---|
| 2815860 | True | True | True | 82 | 1312 |
| 2815861 | True | True | True | 83 | 1328 |
| 2815862 | True | True | True | 86 | 1376 |
| 2815863 | True | True | True | 85 | 1360 |
| 2815864 | True | True | True | 80 | 1280 |
| 2815865 | True | True | True | 85 | 1360 |
| 2815866 | True | True | True | 86 | 1376 |
| 2815867 | True | True | True | 88 | 1408 |

**8/8 seeds matched exactly.**

### 100,000-schedule simulation (corrected, true native)

| metric | value |
|---|---|
| mean_rounds | 85.04589 |
| mean_commit_size | 1.49331 |
| frontier_hit_rate | 0.52466 |
| mean_offset | 2.14474 |
| fraction_offset_ge8 | 0.00690 |

`full_window_commit_hit` has no meaning for native (unbounded eligible
window per round, unlike the adaptive `W=16` arms) and is omitted.

### NFE cross-check (hard gate, resolved before Part 3)

`16 * mean_rounds = 1360.734` vs. the real, already-measured
`mean_nfe = 1359.12` (from `outputs/p14h/phase1/native/native_n1000.json`
metadata, N=1000 real native generations) — discrepancy **1.614**, well
within the 5.0 tolerance. **Passed.**

### Magnitude of the original bug

Phase A's buggy "native" (actually a replay of the trained
`policy_step600.pt`): `mean_rounds=76.34`, `frontier_hit_rate_full_window
(mislabeled "frontier_hit_rate")=0.0166`, `mean_offset=7.224`.

Corrected true native: `mean_rounds=85.05`, `frontier_hit_rate=0.5247`,
`mean_offset=2.145`. The trained policy's full-window-commitment rate
(1.7%) and the true native planner's frontier-hit rate (52.5%) are not
comparable quantities at all — confirming the original bug invalidated
Phase A's entire alpha-selection rationale, not just its numeric value.

## Part 2 — Corrected frontier-hit metric, 100k simulation, alpha comparison

### Metric fix

`mandatory_prefix` (`src/rl/adaptive_window.py`) guarantees `E[0] == min(U)`.
Correct metric: `frontier_hit(f, committed_positions) = f in committed_positions`,
equal to `bool(mask[0])` for sorted adaptive `E`/mask. Verified against the
task's own worked examples: sparse `E=[2,5,11]`, masks
`[1,0,1]/[0,1,1]/[1,1,1]` → hits `1,0,1`; native group `[5,2]`, frontier `2`
→ hit `True`, offsets `[3,0]`. Old buggy metric (`all(mask)`, full-window
commitment) preserved under the explicit name `full_window_commit_hit` for
comparison.

### 100,000-schedule simulation, all 4 alphas (corrected)

| alpha | mean_rounds | frontier_hit_rate | full_window_commit_hit_rate | mean_offset | fraction_offset_ge8 |
|---|---|---|---|---|---|
| 0.00 | 84.922 | 0.2402 | 0.0439 | 7.395 | 0.5130 |
| 0.15 | 84.920 | 0.3746 | 0.0128 | 5.347 | 0.3338 |
| 0.30 | 84.924 | 0.5029 | 0.0118 | 3.300 | 0.1413 |
| 0.50 | 84.932 | 0.6240 | 0.0118 | 1.957 | 0.0358 |

Every schedule completes within `H=85` (adaptive feasibility, asserted at
runtime for all 100,000 draws per alpha).

### Which alpha is closest to native?

| alpha | abs_offset_diff_from_native | abs_frontier_diff_from_native |
|---|---|---|
| 0.00 | 5.250 | 0.284 |
| 0.15 | 3.202 | 0.150 |
| 0.30 | **1.155** | **0.022** |
| 0.50 | **0.188** | 0.099 |

**Closest by mean_offset: alpha=0.50** (diff 0.188). **Closest by
frontier_hit_rate: alpha=0.30** (diff 0.022). The two metrics disagree —
this is reported descriptively only; per the task, both alpha=0.30 and
alpha=0.50 are evaluated regardless of which is "closest."

## Part 3 — Arms C (alpha=0.30) and D (alpha=0.50)

### Checkpoint construction and equivalence

Checkpoints built via `scripts/eval/p14i_build_position_bias_checkpoints.py
--extra-pairs c_alpha0.3:0.30 d_alpha0.5:0.50` (MLP + Transformer, both
architectures, Arms A/B checkpoints verified byte-identical before/after via
md5sum). Persistence round-trip verified: reloaded `bias_init` matches
`-alpha*d` for `d in [0,16)` within `atol=1e-6`, `position_bias == bias_init`
exactly, for all 4 (arch x alpha) combinations.

MLP-vs-Transformer equivalence (`p14i_posbias_equivalence_check.py --pairs
c_alpha0.3:0.30 d_alpha0.5:0.50`, 8 fixed seeds each):

| arm | all_ok | n_seeds |
|---|---|---|
| c_alpha0.3 | True | 8 |
| d_alpha0.5 | True | 8 |

Both passed — MLP only was dispatched for production generation (same
compute-saving rationale as Phase A).

### Generation

`scripts/eval/p14i_phase_a_launcher.py --root outputs/p14i/phase_c --arms
posbias_c_alpha0.3 posbias_d_alpha0.5 --num-workers 8`, 4 persistent workers
per A40 (8 total across 2 GPUs), same `base_seed=2815860` and
`(seed, seed+3_000_000)` seed-pair scheme as every prior P14i/P14h arm,
resumable shards (`p14h_shards.py`, unchanged). 1000 samples per arm (2000
total).

Completion reports (both arms):

| arm | total_records | distinct_sample_ids | distinct_seeds | all_length_128 | all_budget_feasible |
|---|---|---|---|---|---|
| posbias_c_alpha0.3 | 1000 | 1000 | 1000 | True | True |
| posbias_d_alpha0.5 | 1000 | 1000 | 1000 | True | True |

## Part 4 — Text-quality comparison (6 corpora)

Scored with the identical Phase A/P14h pipeline: `compute_gen_ppl.py`
(gpt2-large), `compute_gen_ppl_flm.py` (gpt2-large, max-length 128),
`robust_mauve_bootstrap.py --reference-seed 42 --mauve-seed 1` against the
existing `outputs/p14g/mauve/reference_subsets_n1000.json` (never rebuilt),
`p14i_aggregate_diversity.py`. Native/step0/alpha=0.0/alpha=0.15 rows are
reused verbatim from their existing scored outputs (P14h Phase 1 / P14i
Phase A) — **not regenerated or rescored**.

| corpus | mean_rounds | mean_nfe | clean_genppl | flm_genppl | mauve_mean | mauve_subset_sd | filtered_entropy | rep_4grams | mean_sep |
|---|---|---|---|---|---|---|---|---|---|
| native | 84.945 | 1359.12 | 158.09 | 108.15 | **0.8110** | 0.0287 | 4.2546 | 0.00173 | 5.301 |
| step0 | 78.408 | 1254.53 | 184.19 | 127.55 | 0.6883 | 0.0588 | 4.2241 | 0.00156 | 5.164 |
| alpha=0.00 | 84.928 | 1358.85 | 174.92 | 119.12 | 0.7076 | 0.0426 | 4.2201 | 0.00184 | 5.305 |
| alpha=0.15 | 84.913 | 1358.61 | **159.71** | **109.63** | 0.7695 | 0.0265 | 4.2528 | 0.00071 | 5.275 |
| alpha=0.30 (Arm C, new) | 84.920 | 1358.72 | 159.91 | 109.81 | 0.7487 | 0.0274 | 4.2460 | 0.00186 | 5.259 |
| alpha=0.50 (Arm D, new) | 84.921 | 1358.74 | 164.19 | 111.92 | 0.7558 | 0.0412 | 4.2538 | 0.00193 | 5.297 |

### Paired MAUVE deltas (per-subset, same 5 N=1000 reference subsets)

Against **alpha=0.15**:

| target | mean_delta |
|---|---|
| alpha=0.00 | −0.0619 |
| alpha=0.30 | −0.0208 |
| alpha=0.50 | −0.0137 |

Against **native**:

| target | mean_delta |
|---|---|
| alpha=0.00 | −0.1034 |
| alpha=0.15 | −0.0415 |
| alpha=0.30 | −0.0623 |
| alpha=0.50 | −0.0553 |

All deltas are per-subset differences on the **same single generated
corpus** scored against 5 different reference subsets — this is
reference-subset sampling noise (subset SD column above), not
generation-to-generation variance (single-seed generation throughout, as in
every prior P14 phase).

### Key finding: schedule proximity to native does not predict text quality

Both alpha=0.30 and alpha=0.50 were chosen specifically because their
schedule statistics are closer to the corrected native reference than
alpha=0.15's (Part 2: alpha=0.30 closest by frontier_hit_rate, alpha=0.50
closest by mean_offset). **Neither beats alpha=0.15 on measured text
quality.** alpha=0.15 has the best MAUVE (0.7695) and the best GenPPL
(clean 159.71 / FLM 109.63) of all four adaptive arms, including the two
new stronger-bias arms. alpha=0.50 is in fact measurably worse than
alpha=0.15 on GenPPL (164.19 vs. 159.71 clean) despite being schedule-wise
the single closest alpha to native by mean_offset.

## Correction to `docs/p14i_phase_a.md`

A short correction note has been added to Phase A's schedule-simulation /
alpha-selection section, pointing here and clarifying that (1) the "native"
reference used there was actually a replay of the trained
`policy_step600.pt`, not the generator's own planner, and (2) the
frontier-hit metric measured full-window commitment, not frontier hits. Phase
A's generation results themselves (Arms A/B GenPPL/MAUVE/diversity numbers)
are unaffected and unchanged.

## Recommendation

**Keep alpha=0.15 (Phase A's Arm B) as the best-performing initialization
tested to date.** It has the highest MAUVE (0.7695) and the lowest/best
GenPPL (clean 159.71, FLM 109.63) among all four adaptive position-bias
arms — including the two new, schedule-wise-more-native arms introduced in
this phase. alpha=0.30 is schedule-wise the closest alpha to native by
frontier_hit_rate, and alpha=0.50 is the closest by mean_offset, yet both
score worse on MAUVE than alpha=0.15, and alpha=0.50 additionally scores
worse on GenPPL. This confirms the task's own framing exactly: **similar
schedule statistics alone do not establish better text quality.** A
schedule that looks more "native" by one or two summary statistics is not
the same as generating text closer to native in actual quality — the two
new arms' extra positional bias appears to trade off against something the
offset/frontier-hit statistics don't capture (plausibly over-constraining
*which* tokens get committed early, not just *how far* from the frontier).
Do not deploy alpha=0.30 or alpha=0.50 in place of alpha=0.15 based on this
evaluation.

## Suggested next experiment (not implemented, evaluation-only phase)

For the next training experiment, compare an entropy-floor penalty
`lambda_h=8` vs. a higher fixed weight such as `16` (holding `h_floor=0.85`,
all else constant) — no constrained RL, no adaptive multiplier, no new
reward term. Note that changing this weight cannot affect the untrained
evaluations reported in this phase.

## Tests

`tests/test_p14i_c_planner_fix.py` — 37 tests, all passing (frontier-hit
metric against worked examples, schedule-only exact-coverage/no-BOS/no-empty-
group invariants across 10 seeds, within-group order preservation, adaptive
feasibility-within-H=85 across all 4 alphas x 5 seeds).

Full suite (`pytest tests/ -q`): **667 passed, 26 skipped** — exactly the
prior 630-passed Phase B baseline plus the 37 new tests here, zero
regressions.

## Commands (for reproduction)

```bash
# Part 1: true native reference (100k schedules + 8-seed verification + NFE cross-check)
PYTHONPATH=. python3 scripts/eval/p14i_native_schedule_reference.py

# Part 2: corrected simulation (4 alphas, 100k schedules each) + alpha comparison
PYTHONPATH=. python3 scripts/eval/p14i_schedule_simulator.py
PYTHONPATH=. python3 scripts/eval/p14i_c_alpha_comparison.py

# Part 3: checkpoints, equivalence, generation
PYTHONPATH=. python3 scripts/eval/p14i_build_position_bias_checkpoints.py \
  --extra-pairs c_alpha0.3:0.30 d_alpha0.5:0.50
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python3 scripts/eval/p14i_posbias_equivalence_check.py \
  --pairs c_alpha0.3:0.30 d_alpha0.5:0.50 --out-dir outputs/p14i/phase_c/verify
PYTHONPATH=. python3 -u scripts/eval/p14i_phase_a_launcher.py \
  --root outputs/p14i/phase_c --arms posbias_c_alpha0.3 posbias_d_alpha0.5 --num-workers 8

# Part 4: merge shards, score, export, compare
PYTHONPATH=. python3 -c "
from scripts.eval.p14h_merge_shards import merge_arm
for arm in ['posbias_c_alpha0.3', 'posbias_d_alpha0.5']:
    merge_arm('outputs/p14i/phase_c', arm, f'outputs/p14i/phase_c/{arm}/{arm}_n1000.json')
"
for arm in posbias_c_alpha0.3 posbias_d_alpha0.5; do
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python3 scripts/eval/compute_gen_ppl.py \
    --samples-path outputs/p14i/phase_c/$arm/${arm}_n1000.json \
    --output-path outputs/p14i/phase_c/metrics/${arm}_cleanppl.json
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python3 scripts/eval/compute_gen_ppl_flm.py \
    --samples-path outputs/p14i/phase_c/$arm/${arm}_n1000.json \
    --output-path outputs/p14i/phase_c/metrics/${arm}_flmppl.json
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python3 scripts/eval/robust_mauve_bootstrap.py \
    --input "$arm=outputs/p14i/phase_c/$arm/${arm}_n1000.json" \
    --output-dir outputs/p14i/phase_c/mauve \
    --dataset-path /scratch/khiem.tran@ad.wsu.edu/blockflow_p14_data/lm1b_test_bs128_packed_setflow.dat \
    --reference-subsets-json outputs/p14g/mauve/reference_subsets_n1000.json \
    --reference-seed 42 --mauve-seed 1 --device-id 0
done
PYTHONPATH=. python3 scripts/eval/p14i_aggregate_diversity.py \
  --inputs posbias_c_alpha0.3=outputs/p14i/phase_c/posbias_c_alpha0.3/posbias_c_alpha0.3_n1000.json \
           posbias_d_alpha0.5=outputs/p14i/phase_c/posbias_d_alpha0.5/posbias_d_alpha0.5_n1000.json \
  --output-path outputs/p14i/phase_c/metrics/diversity_stats.json
PYTHONPATH=. python3 scripts/eval/p14i_c_export_sample_text.py
PYTHONPATH=. python3 scripts/eval/p14i_c_build_comparison_table.py

# Part 5: tests
PYTHONPATH=. python3 -m pytest tests/test_p14i_c_planner_fix.py -q
PYTHONPATH=. python3 -m pytest tests/ -q
```
