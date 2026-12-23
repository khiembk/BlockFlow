# P14e — Correcting two P14d diagnostic scripts, and a clean W=16/H=85 baseline

**Status: complete.** Patched two counting/labeling bugs in the P14d
diagnostic scripts, added regression tests, reran the affected measurements
on fresh traces, and ran a clean W=16/H=85 baseline. No training, no
sampler/GRPO/reward/network/checkpoint changes — diagnostics-only, exactly
as scoped.

## 0. Setup

Repo `khiembk/BlockFlow`. `main` at `c70d054` is a merge commit that is
byte-identical in tree content to our branch `p14-stage2-grpo` at `40f3b2a`
(`git diff 40f3b2a c70d054` is empty) — continued work on
`p14-stage2-grpo` directly, consistent with every prior P14 phase's
branch/PR pattern. Working tree was clean before starting; all P14c/P14d
artifacts under `outputs/p14c/`, `outputs/p14d/` (gitignored) were
preserved untouched. New outputs written under `outputs/p14e/`. H100 OWT
checkout/environment/checkpoints never touched.

Frozen throughout: LM1B `ba130000` generator, 16 uniform-physical Euler
calls/solve, the external GPT-2-small training scorer, GPT-2-large
evaluation scorer. No sampler, GRPO loss, reward weight, network, or
checkpoint was modified — only the two **analysis** scripts.

## 1. Bug 1: acceptance counts conflated mandatory and discretionary positions

`scripts/eval/p14d_proposal_commitment_analysis.py`'s `acceptance_rate_by_category`
counted EVERY candidate position in EVERY round, including the mandatory
prefix (`idx < r`) and fully-deterministic rounds (`r >= n` or `n <= 1`) —
positions that are **always committed by construction, independent of
token identity** — mixed in with genuine discretionary policy choices. A
second, independent bug: the frontier-offset bin used the candidate's
INDEX within the per-round eligible array as if it were a token-position
offset, which is wrong whenever `eligible_positions` is sparse (gaps from
already-committed positions) — e.g. `eligible_positions=[2,5,11]`, `r=1`:
only indices 1 and 2 are discretionary, with TRUE frontier offsets of
`5-2=3` and `11-2=9`, not the naive index-based `1` and `2`.

**Fix**: `process_round()` now accumulates two fully separate tables —
`*_all_positions` (the old all-inclusive counting, kept as an explicitly-labeled
DESCRIPTIVE statistic) and `*_discretionary` (excludes every mandatory
position and every fully-deterministic round — the correct basis for any
preference claim) — plus a corrected offset,
`eligible_positions[idx] - eligible_positions[0]`. Category labels are
`"top100"`/`"other"` (never "rare" — the top-100 list is a frequency rank,
not a grammatical claim, unchanged from P14d:
`outputs/p14d/calibration/top100_concentration_list.json`). The
budget-ratio bin is now a literal numeric `b/A` range (`"b/A>=0.90"`,
`"b/A=[0.50,0.90)"`, `"b/A<0.50"`), not a loose/tight value judgment. All
`*_rate` fields are explicitly rates (accepted/proposed), never "odds", and
are `None` (not `0`) when a denominator is empty. `selection_rate_by_bin_discretionary`
nests both categories under each `(confidence, frontier, budget)` bin so
they sit side by side for direct comparison, and the report includes
`num_bins_with_both_categories` / `num_bins_total`.

### Tests (`tests/test_p14e_proposal_commitment.py`, 7/7 pass)

Constructed `LocalAdaptiveRoundRecord` instances directly (no GPU): a
fully-deterministic round (excluded entirely from discretionary tables), a
partially-mandatory round (`r=2, n=5`, verifying the idx<r/idx>=r split),
the exact sparse `[2,5,11]`/`r=1` scenario from the spec (confirms the two
true offsets 3 and 9 land in DIFFERENT frontier bins — `near` vs `mid` at
W=32 — while the old naive indices 1 and 2 would have BOTH landed in
`near`, silently merging two genuinely different frontier positions), a
joint-bin-vs-category-total consistency check across three synthetic
rounds, an invariance check (changing the IDENTITY of a forced/mandatory
token changes the all-positions table but leaves every discretionary rate
byte-identical), a both-categories-present bin count, and a null-vs-zero
check for empty denominators.

## 2. Bug 2: per-call "correctness" used a different, call-varying target

`scripts/eval/p14d_flow_confidence_analysis.py` labeled each call's OWN
top1_id as "correct" against the held-out reference, then split that SAME
call's confidence by its own call-varying label. This conflates "is call k
already right" with "does call k's confidence predict what the SOLVE will
converge to" using an inconsistent target at every call, making cross-call
comparison incoherent.

**Fix**: `accumulate_call_data()` now fixes ONE target per candidate
position from the FINAL call only: `final_match = final_id == ground_truth`
(`ground_truth` compared via exact match, explicitly labeled a PROXY
throughout — a valid alternative word can differ from the one reference
token in an unconditional LM). Every call's confidence is ranked against
this SAME `final_match` label via AUROC and average precision (`None`/
`metrics_undefined_single_class=True` when the label set is single-class).
Per-call reference accuracy (`current_call_reference_accuracy_proxy`, the
P14d metric) and a new stability metric (`mean_stability_vs_final_call` =
`entry.top1_id == final_id`, i.e. has this call already converged to the
eventual answer, independent of whether that answer is correct) are kept
as two further, explicitly distinct fields. An assertion confirms matching
position order across all calls in one solve (same `candidate_positions`
tensor every time, so this should always hold — enforced, not assumed).
The repeated-noise-draw statistic is renamed `modal_vote_share` (it
measures the fraction of independent draws agreeing with the position's
modal/most-common token), and its ground-truth-match field is explicitly
labeled `..._reference_proxy`.

### Tests (`tests/test_p14e_flow_confidence.py`, 5/5 pass)

A hand-constructed scenario where call 8 and call 16 disagree at every
position confirms both calls' `final_match` column is identical (the fix),
while `current_call_correct_proxy` and `stable_vs_final` independently
differ both from `final_match` and from each other. A hand-computed AUROC
case verifies the rank-based implementation. A single-class label set
confirms `(None, None)`/`metrics_undefined_single_class=True`, never a
numeric placeholder. A shape-mismatch case confirms the position-order
assertion fires. A final test (reusing the tiny CPU `SetFlow` fixture and
`_make_inputs` helper from `test_p14d_instrumentation.py`) directly counts
`backbone.run_mixed_hidden` invocations and compares `q.argmax()` with the
probe disabled vs. enabled: **identical call count (NFE) and identical
terminal ids in both cases.**

## 3. Run and report

### 3.1 Tests run

```
python3 -m pytest tests/test_p14e_proposal_commitment.py -v   # 7 passed
python3 -m pytest tests/test_p14e_flow_confidence.py -v        # 5 passed
python3 -m pytest tests/ -q                                    # 489 passed, 1 failed, 26 skipped
```

The one full-suite failure (`tests/test_p14_mask_sampler.py::TestExhaustiveDistribution::test_empirical_frequencies_match_exact_probabilities`)
is **pre-existing and unrelated to this patch**: it was never touched by
either P14e fix, collects at position 171 of the suite (confirmed via
`pytest --collect-only`) — well before every P14d/P14e test — so it cannot
have been affected by anything added here, and it passes 3/3 when rerun in
isolation (a Monte-Carlo tolerance test, evidently sensitive to upstream
global RNG state left by some unrelated earlier test). Not a regression.

### 3.2 Reproduced acceptance probe (step-1500, W=32, H=64, N=40, base_seed=1,200,000)

```
python3 scripts/eval/p14d_proposal_commitment_analysis.py \
  --policy-checkpoint outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt \
  --output-path outputs/p14e/metrics/proposal_commitment_analysis_step1500_corrected.json
```

Same frozen generator, same frozen policy, same seeds as the original P14d
run — this reproduces the EXACT same underlying rollout traces, only the
counting logic differs.

| | top100 rate | other rate |
|---|---|---|
| **P14d published (all positions, unlabeled as such)** | 24.72% (3713/15022) | 9.65% (1367/14167) |
| **P14e corrected (discretionary only)** | 24.66% (3701/15010) | 9.35% (1320/14120) |

**The published 24.7% vs. 9.6% finding does NOT change in any meaningful
way.** Mandatory positions made up only ~0.08% (12/15022) of top100
proposals and ~0.3% (47/14167) of other proposals in this N=40/W=32/H=64
configuration — far too small a fraction to have driven the original
result. The ~2.6× preference for committing top100 tokens over other
tokens is a genuine discretionary-only signal, not a mandatory-position
counting artifact.

**Within-bin comparison** (27 of 34 `(confidence, frontier, budget)` bins
have both categories present with nonzero proposals): the top100 rate
exceeds the other rate in **23 of 27 bins (85%)**, including every
high-volume bin — e.g. `confidence>=0.99, frontier mid, b/A=[0.50,0.90)`:
top100 25.0% (1283/5136) vs. other 13.9% (368/2642). The preference holds
within matched strata, not only in the pooled aggregate.

### 3.3 W=16, H=85 baseline

Reused the existing P14d N=150 outputs at `base_seed=1,100,000` for
`native` and the untrained step-0 prior at W=16/H=85
(`outputs/p14d/ablations_n150/{native,adaptive_step0_w16_h85}.json`, and
their already-computed clean/FLM GenPPL — fully compatible, same
checkpoint identity, same seeds). The only missing metric was MAUVE, scored
fresh against the identical packed LM1B reference used throughout
P14a/P14d (`outputs/p14a/mauve/reference_subsets.json`, reference_size=150,
5 subsets).

| Arm | mean NFE | Clean PPL | FLM PPL | h | corpus TTR | MAUVE |
|---|---|---|---|---|---|---|
| native (uncapped reference) | 1359.4 | 157.2 | 109.6 | 0.877 | 0.187 | **0.922 ± 0.047** |
| untrained prior, W=16, H=85 | 1254.8 | 185.9 | 131.4 | 0.872 | 0.175 | **0.906 ± 0.031** |

H=85 caps generation at 16×85=1360 calls; actual mean NFE (1254.8) sits
comfortably under that cap, confirming the budget was respected without a
feasibility violation. MAUVE for the two arms is nearly indistinguishable
(0.922 vs. 0.906) — the step-0 **untrained** prior, run at a budget (H=85)
it was never calibrated against, produces text that is distributionally
close to the fully uncapped native generator. This is consistent with
every other P14d finding about the untrained prior: it is healthy
everywhere it was tested, including this out-of-distribution budget.

Example text (same checkpoint identity, base_seed=1,100,000):

```
native:
"( 7. 20 and 4. 75se respectively ) to a video of the event will be
viewed through the website at www. findtheweb. co. uk. in the california
company case google ' tryout is the largest settlement in th..."

untrained prior, W=16, H=85:
"has long since karzai was the life of a king of " wrote one columnist
robert novak this mahmoud abbas said he was still waiting for time to
deliver humanitarian aid to the gaza strip. mr cameron is al..."
```

Both are coherent, real-feeling news-style text with concrete nouns/names
("karzai", "robert novak", "mahmoud abbas", "gaza strip", "google",
"california") — neither shows any sign of the step-1500 trained policy's
function-word collapse.

## 4. Corrected flow-confidence finding (section 2 fix applied to real data)

Running the corrected script on the same held-out protocol (20 sequences,
5 reveal fractions, calls {4,8,12,14,16}) reveals a **more precise and
different** picture than P14d's original framing:

| call | n | current-call accuracy (proxy) | stability vs. final | AUROC(conf → final_match) | AP(conf → final_match) | mean top1 prob | frac ≥0.99 |
|---|---|---|---|---|---|---|---|
| 4 | 2820 | 6.6% | 32.8% | **0.884** | 0.548 | 0.124 | 0.9% |
| 8 | 2820 | 6.5% | 32.2% | **0.880** | 0.562 | 0.122 | 1.0% |
| 12 | 2820 | 3.7% | 63.8% | 0.838 | 0.458 | 0.349 | 2.1% |
| 14 | 2820 | 3.2% | 78.5% | 0.759 | 0.215 | 0.680 | 33.3% |
| 16 (final) | 2820 | 3.3% | **100%** | **0.534** | 0.034 | 0.755 | **68.5%** |

(`positive_rate_final_match` = 3.26% at every call, by construction — the
same fixed label is used throughout, confirming the fix is applied
correctly; AP's random baseline at this positive rate is ~0.033, so AP=0.034
at call 16 is indistinguishable from chance.)

**Corrected finding: confidence is genuinely informative EARLY in the
solve and specifically LOSES that informativeness as it saturates toward
the final calls** — not "confidence is uninformative throughout," which is
how P14d's framing could be read. At call 4, confidence ranks candidates
against eventual (call-16) correctness almost as well as a strong
classifier would (AUROC 0.88, ~17× the base rate in average precision). By
call 16 — the same point in the solve the policy's own `top1_prob` scalar
feature is computed from — that ranking power has collapsed to
indistinguishable-from-chance (AUROC 0.53) while reported confidence has
saturated (68.5% of candidates ≥0.99). **The specific confidence signal the
policy actually observes is precisely the one that has lost its
correctness-predictive power** — a sharper, more actionable version of the
P14d hypothesis, and direct support for the P14d recommendation to test
earlier/intermediate confidence features as a scalar-only policy input
rather than the saturated final-call value.

Repeated-noise-draw check (renamed `modal_vote_share`, same protocol: 5
sequences, 8 independent draws, reveal fraction 0.5): mean endpoint
confidence 0.767 vs. mean modal vote share only 0.205, and the modal vote
matches the held-out reference only 3.75% of the time — unchanged in
substance from P14d (the rename is a labeling fix only, not a different
underlying computation), confirming the flow endpoint's own probability
does not estimate the true marginal probability over initial noise.

## 5. What changed vs. what didn't

**Changed**: the flow-confidence narrative is now sharper and partially
different — confidence is NOT uniformly uninformative; it carries real
signal early (calls 4-12) and loses that signal specifically as it
saturates near the final calls. The frontier-offset binning for sparse
eligible sets is now correct (affects bin-level reporting precision, not
the top-line conclusion). The acceptance-rate-by-category table is now
correctly scoped to discretionary decisions only, with all-positions kept
as an explicitly separate descriptive statistic.

**Did not change**: the headline P14d finding that the trained policy
prefers committing top100/common tokens over other tokens by roughly 2.6×
survives the discretionary-only correction essentially unchanged (24.7%→24.66%,
9.6%→9.35%), and holds within 85% of matched confidence/frontier/budget
bins, not just in the pooled aggregate. The untrained step-0 prior remains
healthy at every tested configuration, now including a clean MAUVE
confirmation at W=16/H=85 (0.906, close to native's 0.922).

No training, additional sweeps, or further ablations were run beyond what
this report required. Stopping here per scope.
