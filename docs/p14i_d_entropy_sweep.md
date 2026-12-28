# P14i-D — Offline entropy-weight and threshold sweep

## Objective

P14i-C established calibrated position-bias Arm B (alpha=0.15) as the
best-performing adaptive initialization measured so far. This phase asks a
different question before committing GPU time to a real training run: is
the *reward* used for actual RL training
(`lm1b_quality_entropy_floor`, `src/rl/budget_rewards.py`, production
defaults `lambda_h=8.0, h_floor=0.85, lambda_rep4=6.0`, never tuned on any
sweep) well-aligned with MAUVE, and could a different `(lambda_h, h_floor)`
be a better choice? **Entirely offline** — no new SetFlow generation, no
distributional (`R_dist`) reward work, no policy updates, no changes to
production defaults. The only new computation is reconstructing GPT-2-small
reward components for Phase C's two arms (posbias_c_alpha0.3,
posbias_d_alpha0.5), which never had them — via the existing, unmodified
`scripts/eval/p14i_reconstruct_old_reward.py` (offline scoring of
already-generated text, not new generation).

Git revision at the start: the revision containing P14i-C
(`0234ea1`), branch `p14-stage2-grpo`.

## Part 1 — Manifest extension and missing-component reconstruction

`scripts/eval/p14i_build_manifest.py` extended additively (2 new `SOURCES`/
`MAUVE_KNOWN` entries for `posbias_c_alpha0.3`/`posbias_d_alpha0.5`,
full-precision MAUVE means `0.7486664568847385`/`0.7557502013355425` reused
verbatim from Phase C). No-args backward compatibility verified
byte-for-byte against the pre-edit `outputs/p14i/phase_a/manifest.json`.

```
python3 scripts/eval/p14i_build_manifest.py \
  --output-path outputs/p14i/phase_d_entropy/manifest_11policy.json \
  --policies native step0 mlp_step600 transformer_step700 mlp_step1000 \
             transformer_step1000 transformer_step2000 posbias_a_alpha0 \
             posbias_b_alpha0.15 posbias_c_alpha0.3 posbias_d_alpha0.5
# all_ok=True, all 11 policies n=1000, 1000 distinct seeds

python3 scripts/eval/p14i_reconstruct_old_reward.py \
  --manifest-path outputs/p14i/phase_d_entropy/manifest_11policy.json \
  --out-dir outputs/p14i/phase_d_entropy/per_corpus \
  --policies posbias_c_alpha0.3 posbias_d_alpha0.5 --device cuda:0
# posbias_c_alpha0.3: 1000/1000 available, mean_reward=-5.3016
# posbias_d_alpha0.5: 1000/1000 available, mean_reward=-5.3339
```

**Coverage check**: all 11 policies have exactly 1000/1000 available
per-sample records, `sample_id`s exactly `0..999` — no coverage gaps to
flag.

## Part 2 — Baseline reproduction (hard gate)

Recomputing `reward = -mean_nll - 8.0*max(0, 0.85-h) - 6.0*rep4` from each
policy's cached `(mean_nll, h, rep4)` components and comparing against the
cached `reward` field (originally produced by the real, unmodified
`compute_lm1b_quality_entropy_floor_reward`): **matches within 1e-5 for all
11 policies.** This is the gate that must pass before any further analysis
is trusted — it passed on the first run.

As an independent cross-check, the entropy-alone and negative-NLL-alone
Spearman correlations (n=9, using only cached components, nothing newly
derived) reproduce Phase B's `evidence_table.json` values exactly:
entropy rho=**0.833** (Phase B: 0.833), neg-NLL rho=**-0.550** (Phase B:
-0.550).

## Part 3 — The 18-setting reward grid and correlation sweep

18 settings: `lambda_h in {8,16,24,32,48,64} x h_floor in {0.85,0.86,0.87}`,
`lambda_rep4=6` fixed throughout. Full per-setting-per-policy
mean/SD/fraction-penalized/mean-penalty/component-SD table:
`outputs/p14i/phase_d_entropy/reward_grid.json`,
`outputs/p14i/phase_d_entropy/results_table.csv`.

### Spearman correlation (reward vs. MAUVE), one point per policy

| lambda_h | h_floor | rho (n=9) | rho (n=11) | LOO range (n=9) | LOO flag |
|---|---|---|---|---|---|
| 8  | 0.85 | **-0.483** | -0.409 | [-0.619, -0.262] | yes |
| 8  | 0.86 | -0.483 | -0.409 | [-0.619, -0.262] | yes |
| 8  | 0.87 | -0.483 | -0.373 | [-0.619, -0.262] | yes |
| 16 | 0.85 | -0.483 | -0.409 | [-0.619, -0.262] | yes |
| 16 | 0.86 | -0.067 | +0.000 | [-0.310, +0.286] | yes |
| 16 | 0.87 | +0.617 | +0.782 | [+0.452, +0.762] | yes |
| 24 | 0.85 | +0.483 | +0.536 | [+0.310, +0.619] | yes |
| 24 | 0.86 | +0.883 | +0.900 | [+0.833, +0.929] | no |
| 24 | 0.87 | +0.917 | +0.945 | [+0.881, +0.952] | no |
| **32** | **0.85** | **+0.833** | +0.882 | [+0.762, +0.881] | **no** |
| 32 | 0.86 | +0.917 | +0.945 | [+0.881, +0.952] | no |
| 32 | 0.87 | +0.900 | +0.936 | [+0.857, +0.929] | no |
| 48 | 0.85 | +0.917 | +0.945 | [+0.881, +0.952] | no |
| 48 | 0.86 | +0.917 | +0.945 | [+0.881, +0.952] | no |
| 48 | 0.87 | +0.850 | +0.909 | [+0.786, +0.929] | no |
| 64 | 0.85 | +0.917 | +0.945 | [+0.881, +0.952] | no |
| 64 | 0.86 | +0.850 | +0.909 | [+0.786, +0.929] | no |
| 64 | 0.87 | +0.867 | +0.927 | [+0.810, +0.952] | no |

(Bold row = the Stage-1 selected candidate, see Part 6.) LOO flag = dropping
any single policy shifts rho by >0.3 or flips its sign — a red flag for
over-reliance on one data point.

**Headline finding: the current production reward (lambda_h=8, h_floor=0.85)
is *negatively* correlated with MAUVE (rho=-0.483, n=9)**, matching Phase
B's independently-derived `reconstructed_p14g_reward` figure exactly
(rho=-0.483). This is driven by the formula's two components pulling in
opposite directions: entropy alone correlates strongly *positively*
(rho=0.833) while negative-NLL alone correlates *negatively* (rho=-0.550) —
at the baseline's weak `lambda_h=8`, the (wrong-direction) NLL term
dominates. As `lambda_h` increases, the entropy term's influence grows and
the correlation flips sign, stabilizing around **rho ≈ +0.85 to +0.92** for
`lambda_h >= 24` with a tight, non-flagged leave-one-out range. Extending to
n=11 (Stage 2, below) shows the same pattern, slightly stronger throughout.

## Part 4 — Pairwise reward-delta comparisons

Full table across all 18 settings: `outputs/p14i/phase_d_entropy/
pairwise_comparisons.json`. At the production baseline:

| pair (a − b) | MAUVE delta | baseline reward delta | sign matches MAUVE? |
|---|---|---|---|
| native − step0 | +0.1230 | +0.1304 | **Yes** |
| transformer_step1000 − transformer_step2000 | +0.1470 | **-0.1806** | **No** |
| mlp_step600 − mlp_step1000 | +0.0360 | **-0.2383** | **No** |
| posbias_b_alpha0.15 − posbias_a_alpha0 | +0.0619 | +0.1065 | **Yes** |

Two of the four primary pairs are wrong at baseline — both are
**training-drift pairs** (comparing an earlier vs. later checkpoint of the
same arm), exactly where a reward that under-penalizes entropy collapse
would be expected to fail. At the selected candidate (lambda_h=32,
h_floor=0.85):

| pair (a − b) | MAUVE delta | reward delta @ (32, 0.85) | sign matches MAUVE? |
|---|---|---|---|
| native − step0 | +0.1230 | +0.1569 | **Yes** |
| transformer_step1000 − transformer_step2000 | +0.1470 | **+0.1141** | **Yes (fixed)** |
| mlp_step600 − mlp_step1000 | +0.0360 | **+0.1497** | **Yes (fixed)** |
| posbias_b_alpha0.15 − posbias_a_alpha0 | +0.0619 | +0.1609 | **Yes** |

**All four primary pairs are directionally correct at the selected
candidate** — the two training-drift pairs that were wrong at baseline are
both fixed, with no pair that was correct at baseline becoming wrong.

### Extra pairs (after selection, sensitivity only — do not re-select)

| pair (a − b) | MAUVE delta | baseline reward delta | sign match |
|---|---|---|---|
| posbias_b_alpha0.15 − posbias_c_alpha0.3 | **+0.0208** | +0.0154 | Yes |
| posbias_b_alpha0.15 − posbias_d_alpha0.5 | **+0.0137** | +0.0477 | Yes |

Both reused paired-MAUVE deltas (+0.0208, +0.0137) come from only 5
reference subsets scoring a single generation seed each
(`docs/p14i_c_position_bias.md`) — small-sample variation across the 5
subsets was already shown there to occasionally produce sign reversals on
individual subsets even though the mean is consistent; treat the reward's
agreement here as directionally suggestive, not a strong statistical claim.
No ties were observed in any of the 6 pairs at any of the 18 settings.

## Part 5 — alpha=0.15 vs. alpha=0.50 deep-dive

**Does increasing `lambda_h` ever favor alpha=0.50 despite its lower
MAUVE?** No — at every floor tested, alpha=0.15's actual per-sample entropy
shortfall is *smaller* than alpha=0.50's, so the entropy term already
favors alpha=0.15, same direction as the NLL term:

| h_floor | mean per-sample shortfall, alpha=0.15 | mean per-sample shortfall, alpha=0.50 |
|---|---|---|
| 0.85 | 0.00133 | 0.00208 |
| 0.86 | 0.00266 | 0.00308 |
| 0.87 | 0.00512 | 0.00520 |

(Computed from real per-sample `h`, never derived from corpus-mean
entropy — the hinge acts only on the lower tail, and mean entropy alone
cannot distinguish these cases, per the task's own caution.)

3-term reward-gap decomposition (alpha=0.15 minus alpha=0.50) at
`h_floor=0.85`:

| lambda_h | Δ(-mean_nll) | Δ(entropy term) | Δ(rep4 term) | total Δ | entropy dominates? |
|---|---|---|---|---|---|
| 8  | +0.0343 | +0.0060 | +0.0075 | +0.0477 | No |
| 32 | +0.0343 | +0.0241 | +0.0075 | +0.0658 | No |
| 64 | +0.0343 | +0.0481 | +0.0075 | +0.0898 | **Yes** |

Both components always favor alpha=0.15; increasing `lambda_h` only
*increases* alpha=0.15's advantage (the entropy term eventually exceeds the
NLL term in magnitude at `lambda_h=64`, but never flips the total sign).
No setting in the 18-point grid produces a likelihood-preference reversal
for this pair.

### Weight vs. floor discussion

At fixed `h_floor=0.85`, increasing `lambda_h` from 8 to 64 monotonically
widens the alpha=0.15-favoring gap (see table above) and, separately, is
what flips the two training-drift pairs' sign (Part 4) — the correlation
improvement and the pairwise-direction fix both come from the same
mechanism (more entropy weight). At fixed `lambda_h=32`, moving `h_floor`
from 0.85 to 0.87 changes correlation only mildly (+0.833 -> +0.900, n=9)
since very few samples have `h` anywhere near these floors to begin with
(the fraction-penalized column in `reward_grid.json` stays under ~5% for
every policy at every floor tested) — **the floor has much less leverage
than the weight** in this data. No setting flagged "likelihood preference
disappears" for any of the 6 tracked pairs.

## Part 6 — GRPO advantage diagnostics

**Guardrail honored**: no code anywhere in this phase correlates
`group_advantages`' own (mean-centered, near-zero-by-construction) output
against MAUVE.

### Same-policy groups (20 permutations x 125 disjoint groups of 8, all 11 policies)

Averaged across all 11 policies (`outputs/p14i/phase_d_entropy/
grpo_same_policy.json` has the full per-policy, per-setting, per-permutation
breakdown):

| setting | frac groups w/ sign flip | frac top-choice changed | mean within-group rank corr. | winner below orig. floor |
|---|---|---|---|---|
| lh16_hf0.86 | 0.509 | 0.190 | 0.900 | 0.270 |
| **lh32_hf0.85 (chosen)** | 0.498 | 0.159 | **0.865** | 0.270 |
| lh48_hf0.85 | 0.562 | 0.189 | 0.815 | 0.270 |
| lh64_hf0.87 | 0.914 | 0.519 | **0.468** | 0.270 |

`winner below orig. floor` is computed from the fixed baseline-winner
identity (by construction setting-invariant — it only asks whether the
ALREADY-baseline-winning trajectory's own `h` happens to sit below the
baseline floor, 0.85; here always 0.270, consistent across settings).
**A stronger penalty does rerank, not just rescale** — at the chosen
setting, 15.9% of groups change their top-ranked trajectory and the
within-group rank correlation drops to 0.865 (not 1.0); at the extreme
setting `lh64_hf0.87`, reranking becomes severe (rank corr. 0.468, over
half of groups change their top choice) — this is additional, independent
evidence against choosing an extreme weight even though its 9-policy
Spearman correlation looked comparably good.

### Mixed-policy stress test (1000 groups of 4+4 per pair, identical draws across settings)

At the chosen setting (lambda_h=32, h_floor=0.85), classified against the
**baseline-setting** preference (not against lambda=0) via the real,
imported `classify_outcome`:

| pair | baseline pref. rate | pref. rate @ (32,0.85) | wrong→right | right→wrong |
|---|---|---|---|---|
| native vs. step0 | 0.740 | 0.747 | 37 | 30 |
| transformer_step1000 vs. step2000 | 0.205 | **0.637** | 439 | 7 |
| mlp_step600 vs. mlp_step1000 | 0.137 | **0.564** | 427 | 0 |
| posbias_b_alpha0.15 vs. posbias_a_alpha0 | 0.704 | 0.698 | 39 | 45 |
| posbias_b_alpha0.15 vs. posbias_c_alpha0.3 (extra) | 0.498 | 0.489 | 34 | 43 |
| posbias_b_alpha0.15 vs. posbias_d_alpha0.5 (extra) | 0.587 | 0.571 | 25 | 41 |

The two training-drift pairs improve dramatically (0.205->0.637,
0.137->0.564) with very few/zero harmful right-to-wrong flips, consistent
with and reinforcing the pairwise-mean-reward finding in Part 4. The two
position-bias pairs are roughly flat with small, nearly-balanced
wrong-to-right/right-to-wrong counts — a genuinely mixed, not clearly
harmful or beneficial, effect at the group level (same honest framing as
Phase B's mixed-policy stress test). The two extra pairs (added after
selection, sensitivity only) show a similar small, balanced mixed effect.

## Part 7 — Recommendation

**Stage 1 (9 original policies only, drives the recommendation):
recommend lambda_h=32, h_floor=0.85** (unchanged `lambda_rep4=6.0`). This
setting:
- Flips the baseline's negative reward-MAUVE correlation (rho=-0.483) to a
  strong, LOO-robust positive one (rho=+0.833, LOO range [0.762, 0.881],
  not flagged).
- Fixes both primary pairwise comparisons that were wrong at baseline
  (training-drift pairs) without breaking either that was already correct.
- Corresponds to a GRPO mixed-policy preference-rate improvement on exactly
  those same two pairs, with negligible right-to-wrong flips.
- Keeps same-policy group reranking moderate (15.9% top-choice changes,
  rank correlation 0.865) rather than severe.

Several settings with even higher raw correlation also qualified
(`lambda_h=48` or `64` at `h_floor=0.85`, rho=+0.917) — **lambda_h=32 is
chosen over these specifically because the task calls for preferring the
smallest effective weight increase when results are comparable**, and
because the same-policy diagnostics (Part 6) show reranking severity grows
with `lambda_h`. If a team wanted a larger safety margin on the correlation
figure at the cost of more group reranking, `lambda_h=48, h_floor=0.85` is
the next reasonable step (same floor, rho=0.917, LOO range [0.881, 0.952]).

**Stage 2 (11 policies, sensitivity only, does NOT override Stage 1)**:
the same pattern holds and is slightly stronger throughout (rho=+0.882 at
the chosen setting, n=11, vs. +0.833 at n=9) — **no conflict** with the
Stage-1 recommendation. The two extra pairwise comparisons (alpha=0.15 vs.
alpha=0.30/0.50) are directionally correct at both baseline and the chosen
setting and show no conflicting signal.

**Caveat, stated honestly**: every policy here shares the same frozen
generator and the same 1000-sample evaluation corpus per arm — this
ranking is exploratory and descriptive (Spearman at n=9/n=11 is never a
significance test in this project), not a guarantee that training with
`lambda_h=32` will produce a policy that scores higher MAUVE than training
with the baseline. Offline comparisons of this kind cannot establish how an
*updated* policy will behave during actual optimization — only a real
training run can answer that, which is exactly what the next section
proposes.

## Later training plan only — 1,500 optimizer steps per arm (NOT launched here)

A future two-A40 comparison, documentation only:

- **Arms**: GPU 0 = baseline (`lambda_h=8.0, h_floor=0.85, lambda_rep4=6.0`,
  current production defaults, unchanged); GPU 1 = recommended
  (`lambda_h=32.0, h_floor=0.85, lambda_rep4=6.0`). All other settings
  identical between arms.
- **Architecture**: two-layer Transformer (`transformer_blocks=2,
  transformer_heads=4, transformer_ffn_dim=512, hidden_dim=128`), matching
  `configs/rl/grpo_lm1b_p14g_transformer.yaml` exactly.
- **Initialization**: calibrated Arm B, `position_bias_enabled=True,
  position_bias_init_alpha=0.15` (P14i-C's recommendation) — a new
  initialization not present in any existing P14g config, which must be
  added before this comparison can run.
- **Generator**: frozen LM1B-130k checkpoint
  (`setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt`), `num_flow_steps=16`
  (16 Euler calls), `time_schedule=uniform_physical`.
- **Rollout**: `rollout_mode=local_adaptive, window=16 (W=16),
  train_rounds=[85] (H=85), embedding_enabled=false (emb_off),
  use_extended_scalars=true` (15 scalars).
- **Optimization**: `policy_lr=3.0e-5, group_size=8, epochs=2
  (two_pass_ppo=true, i.e. two PPO passes per group), clip_eps=0.2,
  max_grad_norm=1.0, eps_a=1.0e-4` — all matching the existing P14g configs
  exactly.
- **Step target**: `num_updates=1500` (replacing the earlier 1000-step
  target used for the original P14g comparison). Under P14g's two-pass
  counting (`num_groups = num_updates / epochs`, confirmed in
  `src/rl/adaptive_grpo.py` and the production run's own documented
  "500/500 successful groups, 1000/1000 optimizer steps" result in
  `docs/p14g_mlp_vs_transformer.md`): **750 fresh successful groups and
  6,000 rollout trajectories per arm before any retries**
  (`750 groups x group_size 8`).
- **Checkpoints**: save and evaluate at both 1000 and 1500 steps per arm,
  to assess late drift beyond the original 1000-step target.
- **Not implemented or launched in this phase** — this is a specification
  for a future experiment only; no new yaml config file was created.

## Limitations

- Every policy evaluated here shares one frozen generator and evaluates
  against the same single-seed N=1000 corpus per arm — Spearman
  correlations at n=9/n=11 remain descriptive only, never a significance
  test, consistent with every prior P14i phase.
- The mixed-policy and same-policy GRPO diagnostics are offline stress
  tests on FROZEN, already-generated rollouts — they cannot predict how an
  *updated* policy's own future rollouts would score; only real training
  can answer that.
- `rank_spearman_rows` (used for same-policy rank-correlation reporting)
  uses the standard tie-free Spearman formula for a fixed group size of 8;
  reward values are continuous floats and essentially never tie in
  practice, so this is not expected to materially bias the reported
  figures, but is not a tie-corrected estimator.
- The two Phase-C arms' reconstructed reward components are new in this
  phase (not independently cross-checked against a second implementation
  beyond the baseline-reproduction gate, which only validates internal
  consistency, not an external ground truth).
- The "later training plan" section is a specification, not a validated
  prediction — it should not be read as evidence the recommended setting
  will outperform the baseline after real optimization.

## Tests

`tests/test_p14i_d_entropy_sweep.py` — 27 tests, all passing: hinge-formula
correctness (below/at/above floor), baseline reproduction against real
cached records, vectorized-vs-real `group_advantages` exact match
(including the near-zero-variance fallback branch), rank-correlation
sanity (identical/reversed rows), disjoint 125x8 partition coverage (5
seeds), mixed-group draw determinism (identical seed -> identical indices
independent of setting), `classify_outcome` import cross-checks (all 4
buckets + both tied cases), tie detection, and small end-to-end smokes of
both GRPO entry points against real data.

Full suite: `pytest tests/ -q` -> **694 passed, 26 skipped** (667 baseline
from P14i-C + 27 new, zero regressions).

## Commands

```bash
# Part 1
python3 scripts/eval/p14i_build_manifest.py --output-path outputs/p14i/phase_d_entropy/manifest_11policy.json \
  --policies native step0 mlp_step600 transformer_step700 mlp_step1000 transformer_step1000 \
             transformer_step2000 posbias_a_alpha0 posbias_b_alpha0.15 posbias_c_alpha0.3 posbias_d_alpha0.5
python3 scripts/eval/p14i_reconstruct_old_reward.py --manifest-path outputs/p14i/phase_d_entropy/manifest_11policy.json \
  --out-dir outputs/p14i/phase_d_entropy/per_corpus --policies posbias_c_alpha0.3 posbias_d_alpha0.5 --device cuda:0

# Parts 2-7 (CPU only, cached components)
python3 scripts/eval/p14i_d_entropy_sweep.py

# Tests
python3 -m pytest tests/test_p14i_d_entropy_sweep.py -q
python3 -m pytest tests/ -q
```

## Artifacts

- `outputs/p14i/phase_d_entropy/manifest_11policy.json`
- `outputs/p14i/phase_d_entropy/per_corpus/{posbias_c_alpha0.3,posbias_d_alpha0.5}/reconstructed_reward.json`
- `outputs/p14i/phase_d_entropy/baseline_reproduction_check.json`
- `outputs/p14i/phase_d_entropy/reward_grid.json`
- `outputs/p14i/phase_d_entropy/correlation_analysis.json`
- `outputs/p14i/phase_d_entropy/selection.json`
- `outputs/p14i/phase_d_entropy/pairwise_comparisons.json`
- `outputs/p14i/phase_d_entropy/alpha_shortfall_decomposition.json`
- `outputs/p14i/phase_d_entropy/grpo_same_policy.json`
- `outputs/p14i/phase_d_entropy/grpo_mixed_policy.json`
- `outputs/p14i/phase_d_entropy/results_table.csv`
- `scripts/eval/p14i_d_entropy_sweep.py`
- `tests/test_p14i_d_entropy_sweep.py`
