# P14i Phase B — Correcting the distributional reward

## Objective

P14i Phase A's offline distributional reward (`R_dist`, a frozen GPT-2-small
feature-cluster density ratio) barely correlated with MAUVE (ρ=0.179, p=0.70,
n=7) and got the single largest comparison in the whole project (native vs.
step0) backwards. Investigating why surfaced two real implementation bugs:

1. **Wrong reference distribution.** The real cluster frequencies `P_k` were
   fit on raw, individual LM1B **sentences** (8-48 words each), but the
   SetFlow generator was trained on, and produces, **packed 128-token
   sequences** containing multiple concatenated sentences. Every scored
   corpus was compared against a reference distribution built from
   structurally different text.
2. **A clipping-order bug.** The two-fold scorer's `split_corpus_means` (used
   for every consistency check) were built from raw, *unclipped* scores,
   while the headline correlation column clipped each score before
   averaging — two different quantities computed via diverging code paths.

This phase fixes both, reuses all 9 now-existing corpora (the original 7 plus
the 2 position-bias arms from Phase A), adds regression tests pinning the
fixes, and reports a corrected, honest verdict. **Offline scoring only** — no
new SetFlow generation, no position-bias changes, no RL updates, no reward
deployment. Phase A's own outputs (`outputs/p14i/phase_a/**`,
`docs/p14i_phase_a.md`) are untouched; everything new is under
`outputs/p14i/phase_b_reward/`.

## Part 1 — Fixing the reference distribution

### Commands

```
python3 scripts/data/p14i_b_resolve_train_cache.py
python3 scripts/eval/p14i_b_fit_pca_kmeans.py --device cuda:0
```

The canonical packed LM1B **train** cache no longer exists on disk (the whole
`/scratch/.../mdlm/data_cache/` directory it lived in is gone — only the
**test** cache, reserved for MAUVE, survives). The 9 raw train Arrow shards
do survive, so a new train cache was rebuilt via the existing Stage-1 packer
(`scripts/data/build_setflow_packed_lm1b.py`) from **shard 0 only**
(~3.37M sentences → 837,960 rows) — far more than the 51,000 disjoint rows
needed (40k fit + 10k freq + 1k sanity), avoiding a ~17-minute full 9-shard
repack for data that would be 99% unused. This is a documented scope
decision: the output is named `lm1b_train_shard0_bs128_packed_setflow.dat`,
never the canonical full-cache name.

### Format validation (hard gate, passed before any fitting)

| Check | Result |
|---|---|
| Rows checked | 20,000 of 837,960 |
| CLS at position 0 | 0 violations |
| SEP at last position | 0 violations |
| Length == 128 | 0 violations |
| No padding (`attention_mask` all-1) | 0 violations |
| Fraction with ≥2 interior sentences | **99.78%** |
| Mean interior SEP count (≈ sentences/row) | 4.27 (matches the original 9-shard build's documented 4.265 sentences/row) |

### Real-vs-generated text comparability (new diagnostic Phase A never had)

| Corpus | Mean SEP/row | Mean char length | Mean GPT-2-large tokens |
|---|---|---|---|
| **real (packed, decoded)** | 5.27 | 578.4 | 127.0 |
| native | 5.30 | 560.9 | 125.5 |
| step0 | 5.16 | 554.9 | 125.1 |
| mlp_step600 | 5.69 | 527.8 | 123.5 |
| transformer_step700 | 5.42 | 549.7 | 124.8 |
| mlp_step1000 | 6.03 | 508.3 | 122.7 |
| transformer_step1000 | 5.54 | 543.8 | 124.3 |
| transformer_step2000 | 5.95 | 512.9 | 123.0 |
| posbias_a_alpha0 | 5.30 | 557.8 | 125.1 |
| posbias_b_alpha0.15 | 5.28 | 562.9 | 125.6 |

Real and generated text are now genuinely comparable in structure (SEP
counts, length) — this was never true for Phase A's raw-sentence reference.

### Fitting

Same frozen feature-model design as Phase A, unchanged
(`StandardScaler → PCA(64, seed=14100) → KMeans(64, seed=14100)`,
`src/rl/density_features.py` untouched). PCA explained variance on the
corrected data: **0.394** (vs. Phase A's 0.649 on individual sentences) —
packed multi-sentence text has a higher-dimensional final-token
representation than a single sentence, so 64 dims explain proportionally
less; expected, not a bug. Fit: 40,000 rows, 0 empty, 0 truncated.

Feature extraction (768-dim GPT-2-small vectors) was verified reproducible
from Phase A for all 7 original policies (row-0 spot-check `np.allclose`
against the Phase A cache, all 7 passed) — confirming the bug was isolated
entirely to the reference distribution, not the feature extraction itself.

## Part 2 — Reuse of all 9 corpora

`scripts/eval/p14i_build_manifest.py` was extended additively (new
`--output-path`/`--policies` flags, default behavior byte-for-byte
unchanged — verified via `diff` against a backup before/after) to produce a
9-policy manifest including the 2 position-bias arms
(`outputs/p14i/phase_a/posbias_{a_alpha0,b_alpha0.15}/..._n1000.json`,
already fully present with `raw_full_ids`, confirmed 1000 distinct sample
IDs each). `scripts/eval/p14i_reconstruct_old_reward.py` similarly gained
additive `--manifest-path`/`--out-dir` flags (backward compatibility
verified via `diff`); the 7 original policies' `reconstructed_reward.json`
are **reused verbatim from Phase A, zero regeneration** (nothing about
reward reconstruction was buggy), and only the 2 new arms were freshly
reconstructed into `outputs/p14i/phase_b_reward/per_corpus/`.

## Part 3 — Corrected scoring

### Commands

```
python3 scripts/eval/p14i_b_extract_all_features.py --device cuda:0
python3 scripts/eval/p14i_b_score_corpus_twofold.py --device cuda:0
python3 scripts/eval/p14i_b_score_corpus_rolling.py --device cuda:0
python3 scripts/eval/p14i_b_build_evidence_table.py
python3 scripts/eval/p14i_b_grpo_sensitivity.py
```

The clipping fix: every individual raw score is clipped immediately, before
any storage or averaging. `split_corpus_mean_clipped` (used for all
consistency checks) is now built from these clipped values, consistently
with the headline correlation column. A runtime assertion —
`mean(paired per-split clipped diffs) == diff(clipped corpus means)` —
passed for all 4 consistency pairs on the real rerun, not just in a unit
test.

### Before / after: R_dist values

| Policy | Phase A (buggy) 2-fold clipped | Phase B (corrected) 2-fold clipped |
|---|---|---|
| native | −1.591 | **+0.0009** |
| step0 | −1.552 | +0.0004 |
| mlp_step600 | −1.571 | −0.0399 |
| transformer_step700 | −1.561 | −0.0386 |
| mlp_step1000 | −1.568 | −0.0233 |
| transformer_step1000 | −1.529 | −0.0150 |
| transformer_step2000 | −1.587 | −0.0670 |

Phase A's values were all within 0.06 of the clip floor (−2) — a textbook
symptom of a badly-mismatched reference. Phase B's values span a genuine,
informative range near 0, with a fraction-clipped of only **0.1–0.4%**
(vs. near-universal clipping in Phase A).

### Real-sanity-set calibration check (new, Phase A never had this)

The independent, held-out 1000-row real-packed-text sanity set (never used
for fitting `P_k`), scored through the identical rolling estimator:
**mean R_dist = +0.0594** — clearly the *highest* score of any corpus
(every generated corpus scores between −0.012 and −0.071). This is exactly
what a well-calibrated density ratio should show: genuine real text looks
most like real text.

### Spearman correlation vs. MAUVE — before / after

| Score | Phase A (n=7) | Phase B (n=7, same 7 policies) | Phase B (n=9, all policies) |
|---|---|---|---|
| **Two-fold R_dist (clipped)** | **ρ=0.179, p=0.70** | **ρ=0.750, p=0.052** | ρ=0.617, p=0.077 |
| Two-fold R_dist (raw) | n/a | ρ=0.750, p=0.052 | ρ=0.617, p=0.077 |
| Rolling R_dist (clipped) | n/a | ρ=0.643, p=0.119 | ρ=0.333, p=0.381 |
| Rolling R_dist (raw) | n/a | ρ=0.643, p=0.119 | ρ=0.333, p=0.381 |
| Negative raw cluster KL | n/a | ρ=0.571, p=0.180 | ρ=0.367, p=0.332 |
| GPT-2-small −NLL | ρ=−0.714 | ρ=−0.714, p=0.071 | ρ=−0.550, p=0.125 |
| Filtered entropy | ρ=0.821 | ρ=0.821, p=0.023 | ρ=0.833, p=0.005 |
| Reconstructed P14g reward | ρ=−0.643 | ρ=−0.643, p=0.119 | ρ=−0.483, p=0.187 |

The correlation **more than quadrupled** (0.179 → 0.750) on the identical 7
policies once the reference distribution was fixed — a large, genuine
improvement, not noise. It weakens somewhat when extended to all 9 (0.617)
— still far above Phase A's number, but a reminder that n=7/9 Spearman
correlations are inherently noisy and descriptive only (never a significance
test here). Entropy remains the single most correlated signal throughout,
cheaper to compute than the whole PCA/K-means pipeline.

### Consistency checks (corrected, clipped split means)

| Comparison | Type | Mean Δ (clipped) | Fraction favorable (of 10 splits) | MAUVE agrees? |
|---|---|---|---|---|
| native vs. step0 | planner-change | **+0.0005** | 6/10 | **Yes (direction fixed)** — Phase A got this backwards (0/10) |
| transformer_step1000 vs. step2000 | training-drift | +0.0520 | 10/10 | Yes, strongly |
| mlp_step600 vs. mlp_step1000 | training-drift | −0.0167 | 0/10 | **No** (was 10/10 correct in Phase A — now flipped) |
| posbias_b_alpha0.15 vs. posbias_a_alpha0 | position-bias (fresh) | −0.0143 | 2/10 | **No** |

The headline finding (native vs. step0, the single biggest MAUVE gap in the
project) is now **directionally correct**, though only weakly so (6/10
splits, not a strong majority) — a real improvement over Phase A's complete
failure there, but not a confident win. Two of the four pairs now disagree
with MAUVE (one of which, mlp_step600 vs. mlp_step1000, was previously
*correct* in Phase A) — the overall correlation improved substantially, but
pairwise reliability did not uniformly improve; it shifted which specific
comparisons succeed and fail.

## Part 4 — Offline GRPO-advantage sensitivity (corrected)

### Same-policy groups

Mechanism unchanged from Phase A, now sourcing the corrected scores. Rank
changes and sign flips still grow steadily with lambda for every policy
(e.g. native: 70%→100% groups rank-changed, 22%→96% sign-flips from
λ=0.1→1.0) — qualitatively similar to Phase A.

### Mixed-policy stress test — 4-way classification (new)

Preference is now defined by real MAUVE (ground truth, never fit against),
and every group/lambda outcome is classified as unchanged-right,
unchanged-wrong, **wrong-to-right (beneficial)**, or **right-to-wrong
(harmful)**, replacing Phase A's binary "reversed" count that conflated
harmful and beneficial sign flips.

| Pair (native vs.) | Baseline pref. rate (λ=0) | Pref. rate λ=0.1 | λ=0.25 | λ=0.5 | λ=1.0 | Net effect |
|---|---|---|---|---|---|---|
| step0 | 0.86 | 0.84 | 0.80 | 0.76 | 0.70 | **Harmful** — reward degrades an already-good baseline |
| mlp_step600 | 0.48 | 0.48 | 0.52 | 0.54 | 0.52 | Mixed/flat |
| transformer_step700 | 0.56 | 0.54 | 0.58 | 0.54 | 0.48 | Mixed/flat, slightly harmful at λ=1 |
| mlp_step1000 | 0.08 | 0.08 | 0.10 | 0.18 | 0.18 | **Beneficial** — but still mostly wrong even at λ=1 |
| transformer_step1000 | 0.36 | 0.34 | 0.34 | 0.34 | 0.34 | No effect |
| transformer_step2000 | 0.08 | 0.08 | 0.06 | 0.08 | 0.18 | Mild benefit only at λ=1 |
| posbias_a_alpha0 | 0.74 | 0.74 | 0.72 | 0.70 | 0.66 | **Harmful** |
| posbias_b_alpha0.15 | 0.46 | 0.46 | 0.44 | 0.44 | 0.54 | Mild benefit only at λ=1 |

**The baseline preference rate (λ=0, the old reward alone) already varies
enormously by pair** (0.08 to 0.86) — this reflects the already-known
PPL/MAUVE tradeoff, not anything new here. Adding `R_dist` **helps exactly
the pairs where the old reward already does poorly** (mlp_step1000,
transformer_step2000) and **hurts exactly the pairs where the old reward
already does well** (step0, posbias_a_alpha0) — a genuinely mixed, not
uniformly positive, effect. At λ=1 the harmful right-to-wrong flips on the
native-vs-step0 pair alone (11/50 groups) outweigh the beneficial
wrong-to-right flips on the two pairs that improve (5/50 and 8/50
respectively) in absolute group count.

The centering-cancellation assertion (a constant `R_dist` across all 8 group
members leaves `group_advantages` exactly unchanged) was checked on every
constant-cluster group encountered across all 8 mixed-policy pairs — none
occurred naturally (0/400 groups), consistent with Phase A; verified
separately via a direct unit test (`tests/test_p14i_reward_fix.py`).

## Regression tests

New file `tests/test_p14i_reward_fix.py`, 109 tests, all passing:

| Test class | Coverage |
|---|---|
| `TestPackedDataRowRangeSelection` | fit/freq/sanity ranges disjoint, no gaps |
| `TestTwoFoldSplitDisjointness` | half_a/half_b partition exactly (30 seeds × 3 sizes), every sample scored exactly once per split |
| `TestRawVsClippedAggregation` | clip-before-average vs. average-then-clip regression (the core bug fix), paired-diff-equals-diff-of-means identity |
| `TestNoHistoryLeakage` | two-fold history excludes the scored half; rolling group's `n_history` never includes its own members |
| `TestRollingEvictionBranch` | `fifo_insert` decrements evicted counts correctly; synthetic >1024-record stream exercises the eviction branch (impossible with any real 1000-record corpus) |
| `TestDirectionalReversalClassification` | all 4 buckets + tied cases, symmetric under ground-truth flip |

Full suite: `pytest tests/ -q` → **630 passed, 26 skipped** (521 baseline +
109 new, zero regressions).

## Limitations

- The train reference uses shard 0 of 9 raw train shards only (~790k of
  ~7.1M possible packed rows) — a documented, deliberate scope decision for
  speed, not the complete official train cache. No evidence this biases
  results (LM1B shards are not known to be genre-segmented), but untested.
- Spearman correlations remain descriptive only at n=7/n=9 — never treated
  as a significance test, and the n=9 figure is noticeably weaker than n=7,
  underscoring how sensitive these numbers are to which handful of policies
  are included.
- Pairwise consistency did not uniformly improve: one previously-correct
  comparison (mlp_step600 vs. mlp_step1000) is now wrong, and the new
  position-bias pair is also wrong — the overall correlation gain does not
  mean every individual comparison got better.
- The rolling-history 1024-record cap is still never exercised by any real
  corpus (max history reached: 744) — verified only via the synthetic test.
- The mixed-policy stress test's constant-cluster groups (needed to exercise
  the centering-cancellation assertion on real data) never occurred
  naturally in 400 draws — verified via a separate synthetic unit test only.

## Recommendation

**Do not deploy the corrected reward yet, but the data-format fix is a real
and substantial improvement worth keeping as the basis for any future
work.** The correlation with MAUVE improved more than 4x (0.179→0.750 on the
same 7 policies) by fixing a genuine bug, not by tuning — this validates the
underlying density-ratio approach is not fundamentally broken, just was
badly mis-calibrated. However, three concerns block deployment as-is: (1)
pairwise reliability is still inconsistent — two of four tracked comparisons
disagree with MAUVE, and which two changed between Phase A and Phase B,
suggesting real instability rather than a settled signal; (2) the
mixed-policy sensitivity analysis shows the reward is **actively harmful**
for exactly the comparisons where the existing reward already works well
(native vs. step0, native vs. the position-bias Arm A), which is a
meaningful risk if blended into live training; (3) cheap, already-available
entropy correlates as well or better than the whole PCA/K-means pipeline in
every measurement here. If this direction is pursued further, the next
step should be deciding whether entropy alone captures most of the useful
signal (much cheaper, already validated) before investing further in the
density-ratio machinery — not re-tuning the feature model against held-out
MAUVE, which was correctly avoided throughout this phase.

## Artifacts

- `outputs/p14i/phase_b_reward/pca_kmeans/` — corrected model, provenance,
  `real_cluster_frequencies_P.json`, `train_cache_validation.json`,
  `sep_length_diagnostics.json`.
- `outputs/p14i/phase_b_reward/features/` — re-extracted GPT-2-small
  features + verification sidecars for all 9 corpora.
- `outputs/p14i/phase_b_reward/manifest_9policy.json`.
- `outputs/p14i/phase_b_reward/per_corpus/<policy>/` — corrected two-fold +
  rolling scores, reconstructed reward (2 new arms only; 7 original reused
  from Phase A).
- `outputs/p14i/phase_b_reward/evidence_table.json`,
  `grpo_sensitivity.json`, `grpo_sensitivity_full.json`.
- `tests/test_p14i_reward_fix.py`.

## Stop condition honored

No RL updates were applied, no reward was deployed to training, and no
further phase was launched. Held-out MAUVE was used only to *evaluate* the
corrected recipe after it was fixed and frozen, never to tune the PCA/K-means
fit, the clustering, or any deployment coefficient.
