# P14h Phase 1 — Where does the LM1B MAUVE gap appear?

## Objective

P14g found that both the MLP and Transformer adaptive-commitment GRPO controllers
trade distributional realism (MAUVE) for perplexity as training progresses — MLP by
step 600-1000, Transformer on the same trajectory ~700-1000 steps later (see
`docs/p14g_mlp_vs_transformer.md`). What was still unknown: does this gap already
exist before any training happens (an artifact of the adaptive-budget/candidate-
resampling mechanism itself, independent of learning), or does training *introduce*
it (vocabulary drift, shared-phrase template collapse)? The two causes point to
different fixes — a planner/candidate-resampling ablation vs. a reward-shaping change
— so this phase answers the question before either is attempted. **Evaluation only:
all models frozen, no reward or training code touched, no existing artifact
overwritten.**

## Setup and protocol

- Frozen generator: `checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt`,
  sha256 `f58225dc...1d23bf0` (identical to every P14g run; re-verified fresh by this
  phase's own loader, not assumed).
- `uniform_physical` schedule, 16 Euler steps, argmax candidates, length 128.
- Adaptive arms: `local_adaptive` rollout, H=85 max rounds, W=16 candidate window,
  adaptive feasible Bernoulli masks, embeddings off, P14g's 15 scalar features.
  `eligible_positions` correctly threaded for Transformer RoPE (reused `BudgetMaskPolicy`/
  `run_local_adaptive_episode` unchanged).
- Native arm: the generator's own default behavior (`ranked_first_hitting_grid`
  planner, no adaptive policy at all) — `_run_native` in
  `scripts/eval/generate_samples_setflow_budget.py`, already matching the historical
  ba130000-native protocol in `docs/ba200000_1000sample_eval.md`.
- Scoring: clean GenPPL (`compute_gen_ppl.py`) and FLM-compatible GenPPL
  (`compute_gen_ppl_flm.py`, gpt2-large, max-length 128) kept separate, as required.
  MAUVE via `robust_mauve_bootstrap.py` against the **existing**
  `outputs/p14g/mauve/reference_subsets_n1000.json` — N=1000, 5 subsets,
  BERT-base-uncased decoding with special tokens stripped, self-verified via
  `dataset_fingerprint` — so all six policies below score against the literal same 5
  reference subsets as each other and as P14g's own `mlp_step1000`/`transformer_step1000`
  numbers, with no rebuild. The 5 subsets reuse the same generated corpus each time, so
  their spread measures reference-sample variation only, not generation variance.
- Git revision: `992a57a` (branch `p14-stage2-grpo`). Hardware: 2x NVIDIA A40, 48 CPU
  cores.

## Six policies

| Policy | Checkpoint | Samples | Status |
|---|---|---|---|
| native | — (no policy) | 1000 fresh | new |
| step0 | shared untrained prior (verified MLP≡Transformer) | 150 spliced + 850 fresh | new |
| mlp_step600 | `outputs/p14g/mlp/policy_step600.pt` | 150 spliced + 850 fresh | new |
| mlp_step1000 | `outputs/p14g/mlp/policy_step1000.pt` | 1000 | reused from P14g unchanged |
| transformer_step700 | `outputs/p14g/transformer/policy_step700.pt` | 150 spliced + 850 fresh | new |
| transformer_step1000 | `outputs/p14g/transformer/policy_step1000.pt` | 1000 | reused from P14g unchanged |

`mlp_step1000`/`transformer_step1000` are P14g's own final-checkpoint N=1000 outputs,
already scored against the identical reference — reused verbatim, zero new generation.
Only `native`, `step0`, `mlp_step600`, `transformer_step700` needed fresh samples; their
existing N=150 records (seeds 2815860-2816009) were verified (generator sha256,
`feature_schema.num_scalar_features==15`, `embedding_enabled==False`) and spliced in as
sample IDs 0-149 rather than regenerated.

### Step-zero equivalence (hard precondition, verified before anything else)

Both `policy_step0.pt` checkpoints (MLP and Transformer) have an exactly
zero-initialized head, so `compute_adaptive_logits` reduces to the identical
budget-prior-only logit regardless of architecture. This was already visible at N=150
(byte-identical `raw_full_ids`/`nfe` across all 150 existing samples) but was formally
re-verified at the tensor level on 8 fixed seeds
(`scripts/eval/p14h_step0_equivalence_check.py`): identical `compute_adaptive_logits`
output, identical sampled masks, identical final token IDs, **all 8/8 seeds pass**.
Step0 is therefore generated once (from the MLP checkpoint, an arbitrary pick) and
reported as a single shared policy, not `mlp_step0`/`transformer_step0` separately.

## Generation infrastructure and worker benchmark

New eval-only infrastructure, built around the existing sampler rather than modifying
it: `ParallelRolloutPool` (`src/rl/parallel_rollout.py`, unmodified) reused for the two
`local_adaptive` arms (one pool per architecture, swapping weights via
`load_state_dict` between `step0` and `mlp_step600`); a new sibling,
`NativeRolloutPool` (`scripts/eval/p14h_native_pool.py`), for the policy-free native
arm. Neither `src/rl/parallel_rollout.py` nor `scripts/rl/train_grpo_setflow_budget.py`
were touched. Output written as atomic 25-sample shards with a small resume index
(`scripts/eval/p14h_shards.py`), verified for exactly 1000 distinct sample IDs, 1000
distinct seeds, full 128-position generation, and budget compliance per arm before
scoring.

A prior ad-hoc N=1000 eval (P14g) found 8 independent, uncapped subprocesses only
achieved ~2x speedup over a serial run because each process defaulted to ~146 PyTorch
CPU threads, oversubscribing the 48-core host ~24-fold — a fix that was never actually
applied. This time, per-process CPU-thread caps (`OMP_NUM_THREADS`/`MKL_NUM_THREADS`/
`OPENBLAS_NUM_THREADS` sized to `48 // num_workers`, set before each
`multiprocessing.get_context("spawn")` pool is constructed) were applied and 1/2/4
workers-per-GPU were actually benchmarked on real, needed sample IDs (not thrown away):

| Workers/GPU | Total workers | CPU thread cap | samples/sec | Peak GPU mem |
|---|---|---|---|---|
| 1 | 2 | 24 | 0.184 | 985 MiB |
| 2 | 4 | 12 | 0.305 | 1967 MiB |
| **4** | **8** | **6** | **0.350** | **3930 MiB / 46068 MiB** |

8 workers won outright (no GPU-memory pressure at all, <9% used) — confirming this
workload is CPU/Python-bound, not GPU-compute-bound, once threads are capped, unlike
the *training*-time finding (P14f: 2→4 workers/GPU during active GRPO training nearly
doubled wall time per episode because the GPU was already 97-98% saturated by
concurrent backward passes). The two findings don't contradict each other — they
reflect different bottlenecks in different regimes. A serial-vs-parallel correctness
check (5 real IDs, in-process vs. pooled, byte-equal `raw_full_ids`/`nfe`/`decoded_text`)
passed for every arm before any bulk dispatch was trusted.

**Wall time**: generation 20:59→00:21 (3h22m) for all 2550 new local_adaptive samples
+ 1000 native samples combined across 2 GPUs at 8 workers; scoring (clean+FLM GenPPL +
MAUVE, parallelized 2 arms/GPU) a further ~14 minutes.

## Results: six-policy comparison

| Policy | Clean PPL | FLM PPL↓ | MAUVE↑ (mean±std, n=5 subsets) | Entropy (filtered) | TTR ratio | rep-4gram |
|---|---|---|---|---|---|---|
| native | 158.1 | 108.2 | **0.811 ± 0.026** | 4.255 | 0.886 | 0.0017 |
| step0 | 184.2 | 127.6 | **0.688 ± 0.053** | 4.224 | 0.880 | 0.0016 |
| mlp_step600 | 139.2 | 93.2 | 0.680 ± 0.047 | 4.124 | 0.860 | 0.0034 |
| mlp_step1000 | — (not tracked for P14g) | 62.0 | 0.644 ± 0.052 | 4.006 | 0.835 | 0.0063 |
| transformer_step700 | 161.0 | 110.4 | 0.691 ± 0.022 | 4.200 | 0.875 | 0.0015 |
| transformer_step1000 | — (not tracked for P14g) | 99.5 | 0.716 ± 0.048 | 4.172 | 0.869 | 0.0021 |

("Entropy" is filtered continuation entropy, specials excluded — raw full-sequence
entropy is tracked separately in the raw diagnostics but not reported here since it
tracks filtered entropy closely at this length and adds no new signal.)

### Paired MAUVE deltas by reference subset (not just mean-of-means)

| Transition | Subset 0 | Subset 1 | Subset 2 | Subset 3 | Subset 4 | **Mean Δ** |
|---|---|---|---|---|---|---|
| native → step0 | −0.081 | −0.111 | −0.151 | −0.187 | −0.084 | **−0.123** |
| step0 → mlp_step600 | −0.018 | +0.009 | −0.014 | +0.056 | −0.074 | −0.008 |
| mlp_step600 → mlp_step1000 | −0.071 | −0.019 | −0.021 | +0.003 | −0.076 | −0.037 |
| step0 → transformer_step700 | −0.020 | −0.011 | +0.067 | +0.025 | −0.050 | +0.002 |
| transformer_step700 → transformer_step1000 | +0.046 | +0.041 | +0.045 | +0.052 | −0.055 | +0.026 |

**The native→step0 transition is the only one that is negative in all 5 reference
subsets** — a consistent, subset-independent decline, not noise. Every other
transition (step0→intermediate, intermediate→final, within either architecture) is
mixed-sign across subsets and an order of magnitude smaller in mean magnitude. This is
the clearest single piece of evidence in this report: **switching on the
adaptive-budget/candidate-resampling mechanism with an untrained (zero-residual)
policy costs more MAUVE than the next 600-1000 steps of actual GRPO training do, in
either direction, for either architecture.**

## Does lower PPL coincide with vocabulary drift, SEP changes, or shared phrases?

| Policy | JS-divergence (nats, vs. real LM1B) | top100 mass | mean SEP/sample | mean gap between SEPs | cross-sample 4gram share |
|---|---|---|---|---|---|
| real LM1B reference | — | — | 5.23 | 23.3 | 0.0370 (native, for scale) |
| native | 0.0598 | 0.521 | 5.30 | 23.0 | 0.0370 |
| step0 | 0.0626 | 0.529 | 5.16 | 23.6 | 0.0274 |
| mlp_step600 | 0.0671 | 0.586 | 5.69 | 21.3 | 0.0516 |
| mlp_step1000 | 0.0788 | 0.629 | 6.03 | 20.0 | 0.1002 |
| transformer_step700 | 0.0615 | 0.546 | 5.42 | 22.4 | 0.0365 |
| transformer_step1000 | 0.0625 | 0.553 | 5.54 | 21.9 | 0.0416 |

(SEP/UNK special-token rates, truncation rate, decoded-char and GPT-2-large token
lengths were also computed for all six arms plus the real reference — no truncation
and zero UNK tokens anywhere, decoded lengths track the real reference closely
(508-561 chars vs. 579 for real text); see `outputs/p14h/phase1/metrics/sep_and_length_stats.json`
for the full per-arm breakdown.)

**No — the native→step0 MAUVE collapse is *not* a vocabulary-drift effect.**
JS-divergence and top100 mass barely move from native to step0 (0.0598→0.0626,
0.521→0.529), and cross-sample phrase sharing actually goes *down* slightly
(0.037→0.027). All three vocabulary/structure metrics stay essentially flat exactly
where MAUVE falls off a cliff — the step0 MAUVE drop has to come from something else
(most plausibly the planner/candidate-resampling mechanism's effect on sentence
structure or commitment order, not what tokens get chosen).

**Training-induced drift is real, but arrives later and only for MLP.** From step0
onward, JS-divergence, top100 mass, SEP frequency, and cross-sample phrase sharing all
climb steadily for the MLP arm (JS 0.063→0.079, top100 mass 0.529→0.629, cross-sample
sharing 0.027→0.100 — a ~3.7x increase) while staying comparatively flat for the
Transformer arm (JS 0.063→0.063, top100 mass 0.529→0.553, sharing 0.027→0.042). MLP
also develops noticeably shorter, choppier sentences over training (mean tokens
between separators: 23.6→20.0) while Transformer's shortens much less (23.6→21.9).
This exactly matches the acceptance-rate-by-category and MAUVE findings in P14g and
below: **the training-induced component of the gap is real and architecture-dependent,
but it is a second, smaller, later effect layered on top of the much larger
mechanism-driven step0 gap.**

The ten most cross-sample-shared 4-grams are LM1B news boilerplate ("u. s.", "( reuters
) -", ", \" he said", "....") — present even at step0 (expected, from the frozen
generator's own training distribution) but their per-phrase sequence-counts roughly
double from step0 to mlp_step1000 ("u. s." : 70→106→189 sequences across
step0→mlp_step600→mlp_step1000) while barely moving for transformer (70→82→90-ish
across the matched checkpoints) — a concrete, human-readable illustration of the same
trend. Individual overrepresented-token ratios (beyond the aggregate top100-mass
number) were too noisy to interpret reliably at N=1000 — most of the 30522-dim
vocabulary has only 0-2 real-reference occurrences at this sample size, so per-token
frequency ratios are dominated by sampling noise; this is flagged as a known
limitation rather than over-interpreted.

## Commitment behavior (discretionary acceptance rate by category)

N=40 matched probe (`scripts/eval/p14f_acceptance_probe_step400.py`, reused unchanged,
base_seed=1500000 — distinct N from the N=1000 corpus-level numbers above, labeled
separately per the task's instruction), excluding mandatory-prefix and fully-forced
rounds:

| Policy | top100 rate | other rate | **ratio** |
|---|---|---|---|
| step0 | 0.185 (2553/13765) | 0.190 (2431/12813) | **0.98×** |
| mlp_step600 | 0.206 (2841/13759) | 0.149 (2160/14540) | **1.39×** |
| transformer_step700 | 0.183 (2625/14382) | 0.166 (2378/14299) | **1.10×** |

At step0 there is **no common-token preference at all** (0.98×, within noise of
parity) — exactly as expected for an untrained, zero-residual policy. By step 600/700
this climbs to 1.39× for MLP and only 1.10× for Transformer, the same
architecture-dependent asymmetry as the vocabulary-drift numbers above. Native has no
discretionary selector and is not comparable here.

## Matched sample inspection (fixed IDs, not cherry-picked)

Sample ID 0 (seed 2815860), first ~140 characters of each policy's decoded text:

- **native**: "a. concerns the economy set off 10 political fires over the economic outlook..."
- **step0**: "a building the rules of engagement for military purposes some day - the british military used their land to southern base around kabul..."
- **mlp_step600**: "a soft spot of business life for every penny it earned, so did this to his community, \" he added...."
- **mlp_step1000**: "a phone the size of the bus, but instead the official said authorities could not confirm how the people had received calls..."
- **transformer_step700**: "a building the rules of engagement for instead purposes of terrorism at no more than 23 years as trying..."
- **transformer_step1000**: "a soft spot of business life for every penny it earned, so did this to his community, \" he added. but the plight of more migrant workers is..."

Notable: `step0` and `transformer_step700` agree on the first clause ("a building the
rules of engagement for ...") before diverging — consistent with early rounds being
largely prior-driven and the two checkpoints sharing the same step0 ancestry.
`mlp_step600` and `transformer_step1000` happen to share an identical opening sentence
("a soft spot of business life for every penny it earned, so did this to his
community, \" he added.") before diverging — this is a coincidence of this one seed's
early commitment order, not a general pattern (not observed at the other inspected IDs
1-2; see `outputs/p14h/phase1/` raw records for the full set). Full decoded corpora for
all four newly-generated arms are in `sample_text/p14h_{native,step0,mlp_step600,transformer_step700}_1000samples.md`.

## What this suggests, and what remains uncertain

**The primary native-vs-adaptive quality gap is present before any learning happens,**
and is not explained by vocabulary drift, SEP/sentence-structure changes, or shared-phrase
templating — all three stay flat exactly where MAUVE collapses (native→step0). This
points at the adaptive-budget/candidate-resampling mechanism itself — how eligible
windows are formed, how partial-forced masking interacts with the frozen generator's
own candidate ranking, or how committing in multiple rounds changes which tokens the
solver ever gets to rank — as the first thing to investigate, not the reward function.

**A second, smaller, training-induced effect is real and architecture-dependent**: MLP
develops a genuine common-token preference and vocabulary narrowing starting from
step0's exact parity, while Transformer stays much closer to step0's vocabulary profile
even after a comparable number of training steps (matching P14g's independent finding
that Transformer's own eventual collapse is delayed by ~700-1000 steps, not avoided).

**What remains uncertain**:
- Single seed per arm throughout (same limitation as P14g) — no run-to-run variance
  estimate for any of these numbers.
- The step0 MAUVE gap's *mechanism* is inferred by elimination (not vocabulary, not
  SEP structure) rather than directly isolated — this report did not run a
  planner-only or resampling-only ablation to confirm which specific piece of the
  adaptive mechanism is responsible.
- Per-token overrepresentation ratios are too noisy at N=1000 real-reference samples
  to support fine-grained token-level claims (flagged above, not resolved here).
- `transformer_step700`'s intermediate MAUVE delta (step0→step700: +0.002 mean, mixed
  sign) is close enough to zero that whether Transformer's intermediate checkpoint is
  flat or very slightly *improving* on step0 is not distinguishable from noise at this
  single-seed, 5-subset scale.

## Recommended next experiment

**Prioritize a planner/candidate-resampling ablation, not a reward change.** Since most
of the native-vs-adaptive MAUVE gap is already present at step0 (before any learning)
and is not explained by vocabulary or structural drift, the highest-value next step is
isolating which part of the adaptive-budget mechanism (eligible-window formation,
multi-round partial-forced masking, or the interaction between resampling and the
frozen generator's own candidate ranking) is responsible — e.g. an eval-only ablation
that holds the policy fixed (step0, zero residual) while varying W, H, or the
candidate-resampling rule independently, to localize the effect before touching
training at all. The architecture-dependent *training*-induced drift found here (real,
but secondary) is better addressed afterward, and only then would a vocabulary penalty
or MMD-style feature-distribution reward be worth motivating — any such reward would
need to use training data only, with held-out MAUVE references kept strictly
independent of it, consistent with this project's existing MAUVE-reference discipline.

This is Phase 1 only — no new reward is implemented or trained here. Stopping here per
the task's explicit instruction.

## Artifacts

- Code: `scripts/eval/p14h_*.py` (step0 equivalence check, native pool, atomic shards,
  serial-vs-parallel verification, worker benchmark, phase1 launcher, shard merger,
  real-reference loader, SEP/length stats, vocab drift, cross-sample n-grams).
- Generated corpora: `outputs/p14h/phase1/{native,step0,mlp_step600,transformer_step700}/`
  (shards, merged `{arm}_n1000.json`, `_completion_report.json`).
- Metrics: `outputs/p14h/phase1/metrics/` (clean/FLM PPL, acceptance probes,
  SEP/length stats, vocab drift, cross-sample n-grams).
- MAUVE: `outputs/p14h/phase1/mauve/` (scored against `outputs/p14g/mauve/reference_subsets_n1000.json`).
- Worker benchmark: `outputs/p14h/phase1/bench/worker_count_benchmark.json`.
- Verification reports: `outputs/p14h/phase1/verify/` (step0 equivalence, serial-vs-parallel
  checks per arm).
- Sample text exports: `sample_text/p14h_{native,step0,mlp_step600,transformer_step700}_1000samples.md`.
- Reused from P14g unchanged: `outputs/p14g/{mlp,transformer}/eval/step1000_H85_n1000.json`,
  `outputs/p14g/mauve/reference_subsets_n1000.json`, `outputs/p14d/calibration/top100_concentration_list.json`.
