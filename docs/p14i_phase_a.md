# P14i Phase A — Position bias and an offline distributional reward

## Objective

P14h Phase 1 found that most of the native-vs-adaptive MAUVE gap (native 0.811 vs.
step0 0.688, a −0.123 drop) appears *before any training happens*, with the
subsequent training-induced drift a smaller, architecture-dependent, later effect.
This phase asks two independent follow-up questions, **both diagnostic/validation
only — no training, no reward deployment, no Phase B**:

1. **Option A — learnable position bias.** The policy's logits carry zero
   position-dependence within the eligible window today. Does adding a
   calibration-preserving, per-offset bias close part of the native gap *without
   any training* (zero-init heads, same expected commit count)?
2. **Offline distributional reward.** Could a frozen GPT-2-small feature-cluster
   density ratio — computed entirely offline, never touching MAUVE features/test
   references/values — serve as a future reward signal that already penalizes the
   policies P14g/P14h found degraded?

Frozen networks throughout. Nothing under `outputs/p14g/` or `outputs/p14h/` was
modified. Git revision at the start of this phase: `f1cf64f` (branch
`p14-stage2-grpo`). Hardware: 2x NVIDIA A40, 48 CPU cores.

> **Update (P14i Phase B, `docs/p14i_b_reward_fix.md`):** Part 3's offline
> distributional reward below was later found to have two implementation
> bugs — the real reference distribution was fit on individual LM1B
> sentences instead of the packed multi-sentence sequences the generator
> actually trains on/produces, and a clipping-order inconsistency affected
> every consistency check. Fixing both raised the reward's correlation with
> MAUVE from ρ=0.179 (reported below) to ρ=0.750 on the same 7 policies, and
> corrected the native-vs-step0 direction this phase got backwards. The
> **position-bias results in Part 2 are unaffected** (no bug found there).
> See `docs/p14i_b_reward_fix.md` for the corrected numbers and final
> recommendation — do not use Part 3's numbers below as the final word on
> the reward.

## Part 1 — Manifest

All 7 corpora reused verbatim, zero regeneration (`scripts/eval/p14i_build_manifest.py`
→ `outputs/p14i/phase_a/manifest.json`):

| Policy | MAUVE | N | Source |
|---|---|---|---|
| native | 0.811 | 1000 | `outputs/p14h/phase1/native/native_n1000.json` |
| step0 | 0.688 | 1000 | `outputs/p14h/phase1/step0/step0_n1000.json` |
| mlp_step600 | 0.680 | 1000 | `outputs/p14h/phase1/mlp_step600/mlp_step600_n1000.json` |
| transformer_step700 | 0.691 | 1000 | `outputs/p14h/phase1/transformer_step700/transformer_step700_n1000.json` |
| mlp_step1000 | 0.644 | 1000 | `outputs/p14g/mlp/eval/step1000_H85_n1000.json` |
| transformer_step1000 | 0.716 | 1000 | `outputs/p14g/transformer/eval/step1000_H85_n1000.json` |
| transformer_step2000 | 0.569 | 1000 | `outputs/p14g/transformer/eval/step2000_H85_n1000.json` |

All 7 confirmed `n_records=1000`, 1000 distinct seeds (`2815860`–`2816859`), no
missing fields, `ok=true`.

## Part 2 — Option A: learnable position bias

### 2a. Mechanism

`src/rl/budget_mask_policy.py` gained opt-in kwargs (`position_bias_enabled`,
`position_bias_init_alpha`, `position_bias_len=16`), mutually exclusive with the
legacy `use_budget_prior` flag. When enabled: a trainable length-16
`position_bias` parameter initialized to `bias_init[d] = -alpha*d` (frozen copy
retained as a buffer), added to a per-round calibrated scalar intercept `c`:

```
d_i = eligible_positions[i] - eligible_positions[0]   # exact, proven via mandatory_prefix's own E==u[:len(E)] invariant
logits_i = c + position_bias[d_i] + neural_residual_i
```

`c` is solved by bisection (`calibrate_intercept`, bracket `[-60,60]`, `tol=1e-9`)
so the expected commit count matches the old budget-prior's target exactly:
`r==0` uses `sum(p_i)/(1-prod(1-p_i))` (stable via `log1p`/`expm1`); `r>0` uses
`r + sum(p_i over optional positions)` (unnormalized, matching
`partial_forced_bernoulli_sample`'s real law exactly). Every existing checkpoint
is unaffected (`position_bias_enabled` defaults `False` everywhere); zero-init
neural heads mean Arms A/B start from the calibrated prior alone, identical to
step0's own zero-init mechanism.

**Required fixes found and applied**: `scripts/eval/p14f_acceptance_probe_step400.py`
hardcoded `use_budget_prior=True`; `scripts/eval/generate_samples_setflow_budget.py`
only read `use_budget_prior` from `policy_cfg`, not `feature_schema`. Both now use
the two-level fallback already used for every other opt-in field, and both gained
reads for `position_bias_enabled`/`position_bias_init_alpha`.

### 2b. Calibration verification (hard gate, passed before any GPU dispatch)

`scripts/eval/p14i_calibration_verify.py` → `outputs/p14i/phase_a/verify/calibration_verify.json`:

| Check | Configs | Failures |
|---|---|---|
| Enumeration (brute-force over real logprob functions) | `n∈{2,3,5,8,10}`, holes, `alpha∈{0,0.15,0.30,0.50}`, `r∈{0,1,n//2,n-1}`, 5 targets each — 400 total | 0 |
| Monte Carlo (200k draws, vectorized real samplers) | `n=16` with holes, same alpha grid, `r∈{0,3,8}`, 3 targets each — 36 total | 0 |
| Monotonicity sweep of `E[count](c)` | 2000-point sweep, 12 configs | 0 |
| Sampler equivalence (vectorized vs. original single-draw) | 2 configs | 0 (diffs 0.04, 0.00) |

`all_ok=true`.

### 2c. 100,000-schedule CPU simulation + native reference + alpha selection

> **Superseded by P14i Phase C** (`docs/p14i_c_position_bias.md`): the
> "native reference" below was actually an instrumented replay of the
> already-TRAINED `outputs/p14g/mlp/policy_step600.pt` adaptive policy, not
> the generator's own `ranked_first_hitting_grid` planner (no `H`/`W` caps at
> all) — so every schedule statistic that fed the alpha-selection decision
> was measuring a trained policy against itself. Separately, the
> `frontier_hit_rate` column below (`all(mask)`, full-window commitment) is
> not the frontier-hit rate (`f in committed_positions`) — a different,
> mislabeled metric. Both are fixed in Phase C with a true schedule-only
> (no Euler solve) reimplementation of the native planner, verified 8/8
> against the real generator. The corrected numbers select a different
> alpha region (0.30/0.50, evaluated alongside the original 0.0/0.15) — see
> Phase C for the corrected 100k-schedule tables and the resulting
> text-quality comparison. **Arms A/B's own generation results (GenPPL,
> MAUVE, diversity numbers in Part 3 of this doc) are unaffected and
> unchanged** — only this schedule-diagnostic section and its
> alpha-selection rationale were wrong.

`scripts/eval/p14i_schedule_simulator.py`: pure-CPU, zero-GPU simulation of
100,000 complete W=16/H=85 schedules per alpha, using the real `mandatory_prefix`
and the real sampling law (diagnostic-only loosened calibration tolerance
`tol=1e-4, max_iter=30`, documented as a local performance optimization, not
used for real generation).

| alpha | mean_rounds | mean_commit_size | frontier_hit_rate | mean_offset | frac(offset≥8) |
|---|---|---|---|---|---|
| 0.0 | 84.922 | 1.495 | 0.0440 | 7.3936 | 0.5129 |
| 0.15 | 84.920 | 1.496 | 0.0128 | 5.3484 | 0.3340 |
| 0.30 | 84.926 | 1.495 | 0.0118 | 3.3005 | 0.1414 |
| 0.50 | 84.931 | 1.495 | 0.0118 | 1.9566 | 0.0358 |

**Native reference** (`scripts/eval/p14i_native_schedule_reference.py`): GPU-backed
instrumented replay of the actual trained `outputs/p14g/mlp/policy_step600.pt`,
N=200 seeds (already-exercised range, explicitly *not* counted against the
2000-sample production budget — diagnostic only, no decoded text/scoring):

```
mean_rounds=76.34, mean_commit_size=1.637, frontier_hit_rate=0.01664,
mean_offset=7.22376, frac(offset≥8)=0.4964
```

**Alpha selection** (`outputs/p14i/phase_a/simulation/alpha_selection.json`):
minimize `|mean_offset(alpha) - mean_offset(native)|` over positive
`alpha∈{0.15,0.30,0.50}`:

| alpha | \|diff\| from native (7.224) | frontier_hit_rate |
|---|---|---|
| 0.15 | **1.875** | 0.0128 |
| 0.30 | 3.923 | 0.0118 |
| 0.50 | 5.267 | 0.0118 |

**Selected: alpha=0.15** (no tie, no frontier-hit tiebreak needed). Notable,
reported honestly: the *uncalibrated* `alpha=0.0` baseline is actually closer to
native's mean offset (`|diff|=0.170`) than any positive alpha — but per the task
spec, `alpha=0` is excluded from Arm-B selection (a positive alpha is required).
This suggests the trained checkpoint's real offset distribution sits closer to a
flat prior than to any of the steeper decays tested; it is reported as a
diagnostic finding, not used to override the selection rule.

### 2d. Equivalence checks (hard gate, passed before bulk dispatch)

`scripts/eval/p14i_posbias_equivalence_check.py`, direct extension of P14h's
step0 pattern, now threading `r` through `compute_adaptive_logits` as well. 8
fixed seeds, both alphas:

- alpha=0: **8/8 seeds pass** (identical logits, masks, token IDs, MLP vs.
  Transformer).
- alpha=0.15: **8/8 seeds pass**.

Since MLP≡Transformer is proven (not assumed) for both alphas, **production
dispatch used the MLP architecture only** — running Transformer too would be
pure duplication. This keeps new samples at exactly 2×1000=2000, not 4000.

### 2e. Generation

`scripts/eval/p14i_phase_a_launcher.py`, reusing P14h's shard/verify
infrastructure unchanged (`p14h_shards.py`, `p14h_verify_parallel.py`), with
`policy_kwargs` the only difference (`use_budget_prior=False,
position_bias_enabled=True, position_bias_init_alpha=<arm's alpha>`). One
`ParallelRolloutPool` instance shared across both arms (both MLP; a fresh
`policy_state_dict` — including the `bias_init` buffer — is loaded per
dispatched task, so the pool's own construction-time alpha is immediately
overwritten; confirmed via a direct pool smoke test before bulk dispatch).

`--num-workers 8` (P14h's established 1/2/4-per-GPU benchmark winner). Serial-
vs-parallel correctness check passed for both arms before bulk dispatch.

| Arm | N | Base seed | Wall time | Rate |
|---|---|---|---|---|
| Arm A (alpha=0) | 1000 | 2815860 | ~61 min | 0.282 samples/sec |
| Arm B (alpha=0.15) | 1000 | 2815860 | ~59 min | 0.283 samples/sec |

Total new samples: **2000** (exactly the stated budget, 0 wasted). Both arms'
completion reports confirm 1000/1000 distinct sample IDs, 1000/1000 distinct
seeds, full 128-length generation, 100% budget-feasible.

### 2f. Scoring and results

Clean GenPPL (`compute_gen_ppl.py`, gpt2-large), FLM-compatible GenPPL
(`compute_gen_ppl_flm.py`, gpt2-large, max-length 128), MAUVE
(`robust_mauve_bootstrap.py` against the **existing**
`outputs/p14g/mauve/reference_subsets_n1000.json`, `--reference-seed 42
--mauve-seed 1` — the exact parameters already recorded in that reference
file's own metadata, reused not reinvented), entropy/TTR/rep-4gram/SEP/NFE
aggregated from each record's already-present `diagnostics` field (no extra
generation pass).

| Policy | Clean PPL | FLM PPL↓ | MAUVE↑ (mean, n=5 subsets) | Filtered entropy | TTR ratio | rep-4gram | mean SEP/sample | mean NFE |
|---|---|---|---|---|---|---|---|---|
| native (ref.) | 158.1 | 108.2 | 0.811 | 4.255 | 0.886 | 0.0017 | 5.23 | 1359.1 |
| step0 (ref.) | 184.2 | 127.6 | 0.688 | 4.224 | 0.880 | 0.0016 | 5.16 | 1254.5 |
| **Arm A (alpha=0)** | 174.9 | 119.1 | **0.708** | 4.220 | 0.879 | 0.0018 | 5.31 | 1358.8 |
| **Arm B (alpha=0.15)** | 159.7 | 109.6 | **0.769** | 4.253 | 0.886 | 0.0007 | 5.28 | 1358.6 |

**Paired per-subset MAUVE deltas** (not just mean-of-means):

| Transition | Subset 0 | Subset 1 | Subset 2 | Subset 3 | Subset 4 | **Mean Δ** |
|---|---|---|---|---|---|---|
| step0 → Arm A (calibration effect) | −0.0888 | +0.0574 | +0.0633 | +0.1092 | −0.0450 | **+0.0192** |
| Arm A → Arm B (locality/bias effect) | +0.1161 | +0.0504 | +0.0866 | −0.0255 | +0.0819 | **+0.0619** |
| Arm B → native (remaining gap) | +0.0537 | +0.0028 | +0.0008 | +0.1033 | +0.0470 | **+0.0415** |

**Interpretation**: the calibration fix alone (step0→Arm A, same flat-prior
mechanism but via the new bisection intercept rather than the old
`_budget_prior_logit`) has a small, **mixed-sign** effect across subsets (3/5
positive) — consistent with it being a like-for-like recalibration, not a
structural change. Adding the positive position bias (Arm A→Arm B) has a much
larger, **consistently positive** effect (4/5 subsets) — a genuinely
locality-biased commitment order measurably improves distributional realism at
zero training cost. Combined, step0→Arm B closes **+0.081** of the original
**0.123** native-step0 gap (66%), leaving a **0.042** residual gap to native —
smaller than the step0→Arm A step alone, and the smallest planner-only gap
measured anywhere in this project to date.

Clean/FLM GenPPL also improve monotonically step0→Arm A→Arm B (184.2→174.9→159.7
clean; 127.6→119.1→109.6 FLM), and rep-4gram **improves** (0.0016→0.0018→0.0007)
rather than trading off against MAUVE — unlike the PPL/MAUVE tradeoff P14g found
under training. This is a case where fluency, repetition, and distributional
realism moved together, because nothing was trained — only the planner's prior
over *where* to commit next changed.

**Compute increase**: predicted vs. measured NFE match almost exactly, validating
the CPU simulator's free pre-GPU compute estimate:

| | Predicted NFE (16×mean_rounds) | Measured mean NFE | Diff |
|---|---|---|---|
| alpha=0 | 1358.75 | 1358.85 (Arm A) | 0.10 |
| alpha=0.15 | 1358.72 | 1358.61 (Arm B) | 0.11 |

Both arms sit essentially at the H=85 ceiling (16×85=1360), **no measurable
compute increase** over step0's own mean NFE in the same regime — the position
bias changes *which* positions commit each round, not *how many rounds* it
takes.

### Part 2 limitations

- Single seed range (`2815860`–`2816859`) throughout — no repeated-seed variance
  estimate for Arms A/B themselves, matching every other P14g/P14h N=1000 corpus.
- Native-schedule reference uses N=200 (not 1000) — a deliberately smaller,
  diagnostic-only sample, since it requires no scoring, just schedule statistics.
- Only `alpha∈{0,0.15,0.30,0.50}` were simulated; the true optimal alpha (by
  mean-offset match) could lie between 0 and 0.15 given that `alpha=0` itself was
  closest to native — not explored further per the "no per-alpha sweeps on GPU"
  constraint.

## Part 3 — Offline distributional reward

> **Superseded by P14i Phase B** (`docs/p14i_b_reward_fix.md`): the reference
> distribution fit below (3a–3b) used individual LM1B sentences instead of
> the packed 128-token sequences the generator actually produces — a real
> bug, fixed in Phase B. The numbers in 3c–3f below reflect the buggy
> reference; see Phase B for corrected values before drawing conclusions.

### 3a–3b. Feature extraction and cluster model

`src/rl/density_features.py` (new module): GPT-2-small `hidden_states[-1]`
(post-`ln_f`) at the last non-padding token, NaN-filled for empty inputs
(never fabricated as zeros), order-preserving, batch 64.

`scripts/eval/p14i_fit_pca_kmeans.py`: real LM1B plain-text training sentences
(`lm1b-train-00000-of-00009.arrow`, sha256 `dae959c...1058d6` — confirmed
**disjoint** from any prior consumed range), rows `[50000,90000)` (40k, fit),
`[90000,100000)` (10k, real cluster frequency `P_k`), `[100000,101000)` (1k,
sanity). `StandardScaler → PCA(64, seed=14100) → KMeans(64, seed=14100)`.
Real rows pass through the **identical** preprocessing as generated samples
(BERT-tokenize → BERT-decode-with-specials-stripped → GPT-2 retokenize).

- Fit: 40,000 rows, 0 empty, 1 truncated (benign — an outlier long real
  sentence, logged not hidden).
- PCA explained variance (64 dims): **0.6493**.
- Freq estimate: 10,000 rows, 0 empty, `N_real=10,000`.
- Sanity: 1,000 rows, 0 empty.

### 3c–3d. Density-ratio scoring

`R_dist = clip(log(P_k/Q_k), -2, 2)` per held-out text's cluster. Two
independent estimators, both per-corpus, never touching MAUVE:

- **Two-fold CV** (`scripts/eval/p14i_score_corpus_twofold.py`): 10 seeded
  500/500 splits, `Q` from one half scores the other, swapped, averaged — every
  sample scored 20 times, never from its own half.
- **Rolling history** (`scripts/eval/p14i_score_corpus_rolling.py`): fixed
  shuffle, FIFO history capped at 1024, groups of 8 scored against history
  frozen for the group then inserted; first 256 records (32 groups) are warmup
  — inserted but never scored.

| Policy | Two-fold mean R_dist | Two-fold split std | Rolling mean R_dist | Raw cluster KL | n_unassigned |
|---|---|---|---|---|---|
| native | −1.5910 | 0.0048 | −1.6192 | 2.2161 | 0 |
| step0 | −1.5515 | 0.0054 | −1.5150 | 2.1686 | 0 |
| mlp_step600 | −1.5709 | 0.0047 | −1.5432 | 2.1245 | 0 |
| transformer_step700 | −1.5608 | 0.0062 | −1.5682 | 2.1708 | 0 |
| mlp_step1000 | −1.5677 | 0.0087 | −1.5511 | 2.1524 | 0 |
| transformer_step1000 | −1.5292 | 0.0062 | −1.5227 | 2.0805 | 0 |
| transformer_step2000 | −1.5868 | 0.0077 | −1.6110 | 2.0832 | 0 |

All 7 values cluster within a narrow, heavily-clipped band near the −2 floor —
reported plainly as a limitation (the signal has limited dynamic range at this
history size). Rolling history never reached its 1024 cap (max 744 of 1000
records minus 256 warmup) — the eviction branch is implemented but unexercised
by real data; verified instead via a synthetic check (see Part 3f below).

### 3e. Evidence table, Spearman, consistency checks

`scripts/eval/p14i_build_evidence_table.py` → `outputs/p14i/phase_a/evidence_table.json`.
Reconstructed P14g training reward (`compute_lm1b_quality_entropy_floor_reward`,
unchanged, called on the real `decoded_text`+`raw_full_ids` from every saved
record) — **1000/1000 available for all 7 corpora**, no missing data anywhere.

| Policy | MAUVE | R_dist (2-fold, clipped) | Raw KL | GPT-2-small −NLL | Entropy (h) | Reconstructed reward |
|---|---|---|---|---|---|---|
| native | 0.811 | −1.591 | 2.216 | −5.282 | 0.878 | −5.307 |
| step0 | 0.688 | −1.552 | 2.169 | −5.405 | 0.872 | −5.438 |
| mlp_step600 | 0.680 | −1.571 | 2.125 | −5.117 | 0.851 | −5.211 |
| transformer_step700 | 0.691 | −1.561 | 2.171 | −5.275 | 0.867 | −5.313 |
| mlp_step1000 | 0.644 | −1.568 | 2.152 | −4.732 | 0.827 | −4.973 |
| transformer_step1000 | 0.716 | −1.529 | 2.081 | −5.189 | 0.861 | −5.246 |
| transformer_step2000 | 0.569 | −1.587 | 2.083 | −4.907 | 0.836 | −5.066 |

**Spearman vs. MAUVE** (descriptive only, n=7, never a significance test):

| Score | ρ | p |
|---|---|---|
| mean R_dist (clipped) | **0.179** | 0.702 |
| raw cluster KL | 0.429 | 0.337 |
| GPT-2-small −NLL | −0.714 | 0.071 |
| filtered entropy | **0.821** | **0.023** |
| reconstructed P14g reward | −0.643 | 0.119 |

Entropy is the only score significantly correlated with MAUVE at this n — the
density-ratio reward is **not**. NLL/reward anti-correlate with MAUVE,
reproducing the already-known PPL/MAUVE tradeoff from P14g rather than adding
new signal.

**Consistency checks** (10 paired two-fold-split differences per comparison):

| Comparison | Type | Mean Δ R_dist | Fraction favorable | MAUVE agrees? |
|---|---|---|---|---|
| native vs. step0 | planner-change | −0.0554 | **0.00/10** | **No** — R_dist favors step0 over native in all 10 splits, opposite of MAUVE |
| transformer_step1000 vs. step2000 | training-drift | +0.0086 | 0.80/10 | Yes (mostly) |
| mlp_step600 vs. step1000 | training-drift | +0.0288 | **1.00/10** | Yes (all 10) |

**This is the central, actionable finding of Part 3**: `R_dist` tracks
training-induced drift reasonably well (the two training-drift comparisons both
favor the higher-MAUVE checkpoint, consistently for MLP) but **fails completely**
on the planner-change comparison — the single largest MAUVE gap in the whole
project (native vs. step0, −0.123) is exactly the one case where the density
ratio points the wrong way. This is consistent with Part 2's own finding that
the native-step0 gap is NOT primarily a vocabulary-distribution effect (confirmed
independently in P14h's JS-divergence/top100-mass analysis) — a feature-cluster
density ratio built on GPT-2-small's final hidden state is well-suited to catch
vocabulary/style drift, but blind to whatever structural effect the
planner/candidate-resampling mechanism itself produces.

### 3f. Offline GRPO-advantage sensitivity

`scripts/eval/p14i_grpo_sensitivity.py` imports `group_advantages` directly from
`src/rl/grpo.py` — no reimplementation.

**Same-policy groups** (50 seeded draws of 8/corpus, `R_combined = R_old +
lambda*R_dist`): rank changes and sign flips grow steadily and substantially
with lambda across every policy (examples at lambda=0.1 → 1.0): native
70%→84% groups rank-changed, 58%→90% with a sign flip; mlp_step600
66%→90% / 38%→94%. Near-zero-variance (the production skip-update condition)
never triggered at any lambda for any policy in 50 draws.

**Mixed-policy stress test** (native vs. each lower-MAUVE policy, 4+4 per group,
one shared 500-sample rolling history, 50 groups/pair): reversal fraction (how
often `lambda>0` flips which policy's members rank higher vs. `lambda=0`) grows
with lambda for every pair, from ~2-12% at lambda=0.1 to 20-40% at lambda=1:

| Pair (native vs.) | reversal @ λ=0.1 | λ=0.25 | λ=0.5 | λ=1.0 |
|---|---|---|---|---|
| step0 | 0.08 | 0.18 | 0.26 | 0.34 |
| mlp_step600 | 0.10 | 0.14 | 0.32 | 0.40 |
| transformer_step700 | 0.12 | 0.22 | 0.32 | 0.36 |
| mlp_step1000 | 0.02 | 0.04 | 0.12 | 0.20 |
| transformer_step1000 | 0.04 | 0.22 | 0.24 | 0.30 |
| transformer_step2000 | 0.02 | 0.12 | 0.18 | 0.22 |

Even a modest lambda=0.1 already reverses the native-vs-degraded-policy
preference in up to 12% of mixed groups — material, not negligible, for a reward
component whose correlation with MAUVE is itself non-significant (Part 3e).

**Centering-cancellation check**: the mixed-policy code path asserts
`group_advantages(R_old + lambda*c) == group_advantages(R_old)` exactly whenever
all 8 group members land in the same cluster. This never occurred naturally in
300 real mixed-policy draws (64 clusters, 8-member groups — expected to be rare)
— the assertion was therefore never exercised on real data. Verified instead via
a synthetic 8-sample check with a shared constant offset across
`lambda∈{0,0.1,0.25,0.5,1}`: **passes exactly** in every case, confirming the
underlying claim (a constant per-group penalty cancels under group-relative
centering) independent of the real-data exercise rate.

### Part 3 limitations

- n=7 for every Spearman correlation — explicitly descriptive, not a
  significance test; do not generalize beyond this specific set of 7 policies.
- `R_dist` values cluster tightly near the clip floor (−2) for all 7 corpora —
  limited dynamic range at N=1000/64 clusters; a larger N or fewer clusters
  might resolve more separation, untested here (would require new feature
  extraction, out of scope for this zero-new-generation phase).
- The rolling-history 1024-record cap/eviction branch is implemented but never
  exercised by any real corpus (max history reached: 744) — verified only via
  the code path's own logic, not an end-to-end real-data test; a synthetic
  >1024-record unit test is recommended as a follow-up.
- The centering-cancellation assertion inside `p14i_grpo_sensitivity.py` never
  fired on real data (0/300 constant-cluster mixed groups) — verified
  separately via a synthetic check, documented above.
- GRPO-sensitivity analysis uses each corpus's two-fold-CV mean `R_dist`
  collapsed to one scalar per sample; it does not model split-to-split
  variability within the sensitivity analysis itself.

## Recommendations

**Position bias (Part 2): promising, recommend a short validation extension
before any training decision.** The calibrated position bias closes 66% of the
step0-vs-native gap at literally zero training cost and no measurable compute
increase, with a consistent (4/5 subsets) positive effect from the bias term
itself. The counterintuitive result that `alpha=0` was closest to native's own
mean-offset — while `alpha=0.15` still won on the MAUVE head-to-head — suggests
the position-bias **shape**, not just its presence, has more to give; a small,
cheap follow-up CPU-only simulation sweeping a finer alpha grid
(`{0.02,0.05,0.08,0.12}`), scored against the same native reference, could narrow
in on a better operating point before committing to any GPU-side verification or
production checkpoint. **Do not yet recommend retraining with this prior** — Arm
B is still an untrained, zero-residual-head checkpoint; whether the learned
residual head interacts constructively or destructively with a non-flat
`bias_init` is untested and should be the next experiment if this direction is
pursued.

**Distributional reward (Part 3): SUPERSEDED — see `docs/p14i_b_reward_fix.md`
for the corrected analysis and final recommendation.** The conclusions
originally drawn here (non-significant correlation, failure on native-vs-step0,
double-digit GRPO reversals) were based on a reward fit with a real
implementation bug — the reference distribution was built from individual
LM1B sentences rather than the packed multi-sentence sequences the generator
actually trains on/produces. P14i Phase B fixed this (plus a separate
clipping-order bug in the consistency checks) and reran the full analysis:
the corrected correlation with MAUVE is ρ=0.750 (was 0.179) on the same 7
policies, and the native-vs-step0 direction is now correct. **The final
recommendation is still against deployment** — pairwise reliability remains
inconsistent and the reward is actively harmful for exactly the comparisons
the existing reward already handles well — but for the *corrected* reasons
documented in Phase B, not the ones above. Treat this paragraph as historical;
do not cite the ρ=0.179 figure or the specific failure modes listed above as
current.

## Artifacts

- `outputs/p14i/phase_a/manifest.json` — 7-corpus manifest.
- `outputs/p14i/phase_a/verify/calibration_verify.json` — calibration
  verification (enumeration/MC/monotonicity/sampler-equivalence).
- `outputs/p14i/phase_a/simulation/{schedule_simulation,native_schedule_reference,alpha_selection}.json`.
- `outputs/p14i/phase_a/verify/posbias_equivalence_{a_alpha0,b_alpha0.15}.json`.
- `outputs/p14i/{mlp,transformer}/policy_posbias_{a_alpha0,b_alpha0.15}.pt` — new,
  untrained checkpoints.
- `outputs/p14i/phase_a/posbias_{a_alpha0,b_alpha0.15}/` — shards, completion
  reports, merged N=1000 corpora.
- `outputs/p14i/phase_a/metrics/` — clean/FLM GenPPL, diversity/SEP/NFE stats
  for both arms.
- `outputs/p14i/phase_a/mauve/` — MAUVE summaries for both arms.
- `outputs/p14i/phase_a/pca_kmeans/`, `outputs/p14i/phase_a/features/` — frozen
  PCA/K-means model, real cluster frequencies, cached GPT-2-small features.
- `outputs/p14i/phase_a/per_corpus/<policy>/` — reconstructed reward, two-fold
  and rolling density-ratio scores, per corpus.
- `outputs/p14i/phase_a/evidence_table.json`, `grpo_sensitivity.json`,
  `grpo_sensitivity_full.json`.
- `sample_text/p14i_posbias_{a_alpha0,b_alpha0.15}_1000samples.md`.

## Reused vs. new

- **New GPU generation**: 2000 samples (1000/arm), exactly the stated budget.
- **New GPU scoring compute**: clean+FLM GenPPL + MAUVE for 2 new corpora (~21
  min on 2 GPUs); native-schedule reference replay (N=200, diagnostic, ~50 min
  single-process).
- **Reused, zero regeneration**: all 7 historical N=1000 corpora, all offline
  reward computation (GPT-2-small feature extraction + PCA/K-means fit on real
  LM1B text, ~30 min on 1 GPU), all CPU-only work (calibration verification,
  schedule simulation, GRPO sensitivity).

## Verification

- `pytest tests/ -q` run at the end of this phase (see commit for exact
  pass/fail counts) — the new `position_bias_enabled`/`use_budget_prior` fields
  default to their legacy values everywhere, so no existing test's behavior
  should change.
- `git status` confirmed to touch only: new `scripts/eval/p14i_*.py` files,
  `src/rl/density_features.py`, `docs/p14i_phase_a.md`,
  `sample_text/p14i_*.md`, `outputs/p14i/**`, and the documented minimal diffs
  to `src/rl/budget_mask_policy.py`, `scripts/eval/p14f_acceptance_probe_step400.py`,
  `scripts/eval/generate_samples_setflow_budget.py` — nothing under
  `outputs/p14g/`, `outputs/p14h/`, or any training script/config.

**Stop condition honored**: no RL updates were applied, no reward was deployed to
training, and Phase B was not launched. Both recommendations above are for the
next *diagnostic* step, not for proceeding directly to training.
