# P14d — Diagnosing the P14c LM1B commitment collapse

**Status: diagnosis complete. No training or agent resuming was performed.**
Generator and policy checkpoints frozen throughout; only the generate →
observe → adaptively-commit mechanism's INPUTS were ever modified (eval-only
interventions), never its architecture or training.

## 0. Setup

Repo `khiembk/BlockFlow`, branch `p14-stage2-grpo`, reviewed at `da13cd0`
(confirmed current — no newer remote commits, working tree clean before
this work began). Read `docs/p14c_adaptive_grpo_2xa40.md` and
`configs/rl/grpo_lm1b_local_adaptive.yaml` in full before starting.

Checkpoint (strict loader): batch=130000,
SHA-256=`f58225dcd4b02820870e26a2683c8ea572c065c65c758884ebabaeb941d23bf0`
(matches exactly). Generator and both P14c policy checkpoints
(`policy_step0.pt`, `policy_step1500.pt`) loaded frozen, `eval()`, no
gradients, throughout. Packed BERT LM1B, CLS=101, SEP=102, length=128, 127
targets, argmax decode, 16 uniform-physical Euler calls/solve — never
stopping at SEP, consistent with every prior P14/P14a/P14c run.

`outputs/p14c/adaptive_w32_h32h64_1500/` artifact inventory (all present,
nothing missing): resolved config (`.hydra/config.yaml`), 31 policy
checkpoints (`policy_step{0,50,...,1500}.pt`), training log, 16
`quick_step*_H{32,64}.json` (N=32) per H, 3 `full_step{500,1000,1500}_H{32,64}.json`
(N=150) per H. All seeds verified identical across every checkpoint within
each series/H (quick H=32 base 900000, quick H=64 base 950000, full H=32
base 970000, full H=64 base 980000) — matched-seed comparison across
training is valid.

New P14d outputs live under `outputs/p14d/<purpose>/`, never touching
`outputs/p14c/` (read-only reuse of its saved JSON and checkpoints).

Reference figures from the P14c report, reproduced here for context: H=64
final checkpoint scored 120.3 FLM GenPPL, 3.839 filtered entropy, 0.515
repeated-unigram fraction, 0.0065 MAUVE, 873.4 mean NFE; native scored 106.3
FLM GenPPL. The training log's own `h` metric (0.783–0.789 at the end of
training) sat below the 0.85 soft floor the reward was supposed to enforce.

## 1. Trajectory diagnosis from saved JSON (done BEFORE any new generation)

`scripts/eval/p14d_trajectory_diagnosis.py` reads every `quick_step*`/
`full_step*` file, recomputes the exact `lm1b_quality_entropy_floor` reward
per sample (verifying the GPT-2 scorer's input text is the actual
`decoded_text` field, not a mismatched reconstruction), and computes NFE,
action-size histogram, early-finish rate, valid length, SEP/UNK rates,
raw/filtered entropy, `h`, rep4, repeated-unigram fraction, exact
duplicates, and vocabulary coverage. A fixed top-100 non-special WordPiece
"frequency concentration" list was built from a disjoint LM1B TRAIN
calibration shard (`scripts/eval/p14d_build_concentration_list.py`,
50,000 sentences, 1,419,019 tokens counted, source file SHA-256 recorded —
`outputs/p14d/calibration/top100_concentration_list.json`), explicitly
labeled as a frequency-rank list, not a grammatical "function word" claim.

**Central finding: reward climbs monotonically while corpus-level
type-token ratio (TTR, at matched N=150) collapses, ending up WORSE than
the pre-P14a degenerate-repetition control P14a was built to fix:**

| step | H=32 TTR | H=32 reward | H=64 TTR | H=64 reward |
|---|---|---|---|---|
| 500 | 0.082 | -5.81 | 0.075 | -5.65 |
| 1000 | 0.065 | -5.53 | 0.053 | -5.36 |
| 1500 | 0.047 | -5.44 | 0.038 | -5.30 |

(Native N=150 TTR: 0.186. P14a local-window N=150 TTR: 0.17-0.18. The OLD
degenerate repeated-token control that P14a's entropy-floor reward was
built to prevent: 0.088-0.095 — P14c's *trained* policy ends up BELOW this.)

**Root cause, quantified**: reward = `-NLL - 8·max(0, 0.85-h) - 6·rep4`.
Over training, `h` drops ~0.85→~0.79-0.80 (triggering the penalty as
designed), but NLL improves ~1.1-1.3 nats — worth more to the reward than
the ~0.4-0.5 nat penalty it costs. `lambda_h=8.0` is not large enough to
outweigh the NLL gains GPT-2 hands out for narrowing toward high-frequency
tokens. `rep4` stays near zero throughout (it only catches literal n-gram
repeats, not frequency narrowing).

**The untrained rollout is not blameless either** (matched N=32, since TTR
is sample-size-sensitive and quick/full series must never be pooled): step0
already sits at TTR 0.286-0.296, below native/local's 0.315-0.336, though
far above the old collapse's 0.159-0.179. Training makes a pre-existing
mild bias catastrophically worse — it does not create it from nothing.
Five-seed text trajectory (H=64, same seeds across checkpoints) confirms
this directly: step0 keeps real content ("...expected sales start next
month..."); step500 is already breaking down ("...the ' in been test the '
what ' d what '.."); step1500 is pure function-word loop ("...law to leave
in of as others and so part of on and out we and our as were in...").

## 2. GenPPL/MAUVE across all available checkpoints (confirms no "healthy middle")

| H | step | Clean GenPPL↓ | FLM GenPPL↓ | MAUVE↑ |
|---|---|---|---|---|
| 32 | 500 | 225.1 | 215.5 | 0.0289 |
| 32 | 1000 | 182.2 | 177.5 | 0.0134 |
| 32 | 1500 | 140.9 | 140.5 | 0.0076 |
| 64 | 500 | 183.2 | 181.3 | 0.0248 |
| 64 | 1000 | 140.5 | 141.5 | 0.0089 |
| 64 | 1500 | 118.7 | 120.3 | 0.0065 |

Both GenPPL metrics improve and MAUVE collapses in lockstep at EVERY
checkpoint from step 500 onward — there is no healthy-then-collapsed
transition to pin down further; the exploit is present essentially from the
start of training and simply deepens.

## 3. H=85 eval support, checkpoint-normalization preservation, and train/eval parity

**H=85 fix** (`scripts/rl/train_grpo_setflow_budget.py`): the old
`VALIDATION_SMALL_BASE_SEED[H]`/`VALIDATION_FULL_BASE_SEED[H]` direct dict
indexing raised `KeyError` for any H not in `{32, 64}`. Replaced with
`_resolve_validation_base_seed(H, legacy_dict)`: returns the EXACT legacy
value for H∈{32,64} (900_000/950_000/970_000/980_000, pinned by test),
and for any other H derives a SHA256-based base seed in a disjoint
`[2_000_000, 3_000_000)` band — deterministic, collision-free against the
legacy bands by construction (proven in `tests/test_p14d_h85_seed_helper.py`,
14 tests). Verified standalone (`scripts/eval/p14d_h85_validation_check.py`,
no training loop entered) against both `policy_step0.pt` and
`policy_step1500.pt`: quick (N=32) sweep at H=85, step0, succeeded with
mean_nfe=1235.5 (close to the 1360 max), sensible non-degenerate text, zero
crashes. (Full N=150 serial sweeps at H=85 were too slow to complete within
this session via the single-process serial path — ~80 CPU-minutes for one
N=32 sweep — so the full-N=150 H=85 confirmation was done afterward via the
actual ablation sweep below, which also uses H=85 and succeeded at both
N=32 and N=150.)

**Checkpoint-normalization preservation**: `policy_step1500.pt`'s own
`feature_schema` stores `length_norm=127, h_norm=64.0` verbatim (already
present in the P14c checkpoint format). `run_local_adaptive_episode` and
`_extract_adaptive_observation` already default to exactly these constants
and accept but never require an override — confirmed no code path silently
substitutes a different value for H=85: `H_frac = H/h_norm = 85/64 ≈ 1.33`,
explicitly `>1`, an unambiguous "beyond anything seen in training" signal
to the policy, never rescaled into `[0,1]` (`tests/test_p14d_h85_mask_feasibility.py`,
4 tests, including one that still exercises the override path for a
hypothetical future fresh model trained with different norms).

**Train/eval parity** (`scripts/eval/p14d_train_eval_parity_check.py`): ran
both saved H=64 validation seeds (950000, 950001) through the SERIAL path
(`run_local_adaptive_episode` direct) and the POOLED/worker path
(`ParallelRolloutPool.run_group`, the path real P14c training used whenever
`num_gpus>1`) against the SAME `policy_step1500.pt`. Compared every field
of every round — eligible positions, mandatory prefix `r`, argmax ids,
masks, committed positions, old_logprob, nfe_delta — bit-for-bit.
**Result: PASS on both seeds, zero divergence.** 127 unique commits, no
out-of-window selections, exactly 16 calls/round, confirmed on both. This
rules out a serial/worker infrastructure bug as a contributor — the
collapse is genuine learned policy behavior, not an artifact of how
rollouts were dispatched.

## 4. Frozen ablation sweep (N=32, base_seed=1,100,000, 2×A40)

All 13 arms used the existing CLI (`--method local_adaptive --window W
--budget-rounds H --policy-checkpoint <absolute path>`, plus three new
`--embedding-intervention {zero,permuted,random_position}` flags added for
this work). Verified `--embedding-intervention none` (the default) is
byte-identical to the pre-existing code path (`tests/test_p14d_interventions.py`,
test `test_none_intervention_matches_plain_adaptive_action_fn_bit_identical`,
plus the fact `run_local_adaptive_record`'s `intervention="none"` branch
calls the SAME unmodified `_make_adaptive_action_fn` every pre-P14d caller
used). Zero empty decodes across all 13×32=416 episodes.

| Arm | mean NFE | Clean PPL | FLM PPL | h | rep4 | **TTR** | repeated-unigram |
|---|---|---|---|---|---|---|---|
| native (reference) | 1366.0 | 150.9 | 106.6 | 0.881 | 0.0008 | **0.349** | 0.431 |
| P14a local, W=8, H=85 | 1360.0 | 144.6 | 102.3 | 0.880 | 0.0008 | **0.331** | 0.436 |
| P14a local, W=16, H=85 | 1360.0 | 176.4 | 127.0 | 0.871 | 0.0000 | **0.330** | 0.451 |
| P14a local, W=32, H=85 | 1360.0 | 322.8 | 257.1 | 0.858 | 0.0003 | **0.313** | 0.491 |
| P14c step-0 prior, W=8, H=85 | 1277.0 | 162.3 | 111.9 | 0.872 | 0.0008 | **0.326** | 0.449 |
| P14c step-0 prior, W=16, H=85 | 1258.5 | 195.9 | 138.7 | 0.870 | 0.0003 | **0.330** | 0.452 |
| P14c step-0 prior, W=32, H=85 | 1229.0 | 319.8 | 240.5 | 0.859 | 0.0008 | **0.308** | 0.471 |
| P14c step-0 prior, W=32, H=64 | 997.5 | 307.3 | 230.6 | 0.846 | 0.0005 | **0.294** | 0.499 |
| **P14c step-1500 (trained), W=32, H=64** | 890.5 | 123.1 | 124.8 | 0.797 | 0.0003 | **0.090** | 0.720 |
| **P14c step-1500 (trained), W=32, H=85** | 1034.0 | 115.4 | 118.0 | 0.798 | 0.0003 | **0.090** | 0.721 |
| step-1500, zero candidate embeddings | 1024.0 | 395.1 | 247.9 | 0.849 | 0.0010 | **0.266** | 0.502 |
| step-1500, permuted candidate embeddings | 961.5 | 310.2 | 240.4 | 0.853 | 0.0029 | **0.288** | 0.493 |
| step-1500, random feasible positions at learned size | 982.5 | 327.3 | 255.5 | 0.853 | 0.0016 | **0.293** | 0.499 |

**This is the decisive, controlled evidence for the whole investigation:**

1. **Every untrained arm is healthy, including the H=85 extrapolation.**
   The step-0 (untrained, prior-only) policy at W∈{8,16,32}, H=85 — the
   EXACT same budget the trained policy later also ran at — scores TTR
   0.308-0.330, close to native (0.349) and the P14a random-local controls
   (0.313-0.331). Locality (fixed window W) and budget extrapolation (H=85
   on a policy never trained past H=64) do NOT by themselves cause
   collapse.
2. **The SAME trained weights collapse identically at both H=64 (trained)
   and H=85 (extrapolated): TTR=0.090 in both cases.** The collapse is a
   property of what the policy LEARNED, not of a specific budget. Reported
   actual mean NFE differs (890.5 vs 1034.0) as expected, but neither
   budget "fixes" or "worsens" the collapse — H85 alone does not ensure
   matched compute, and compute was not the variable that mattered here.
3. **Each of the three embedding interventions, applied ONLY to the
   trained step-1500 policy's input (generator ids, scalar features,
   candidate order, and generator RNG all untouched, per spec), nearly
   fully RESTORES healthy diversity**: zeroing candidate embeddings (TTR
   0.266), permuting them within the eligible set (TTR 0.288), or keeping
   the policy's own learned commit-SIZE but randomizing WHICH optional
   positions fill it (TTR 0.293) — all land close to the healthy
   native/local/step-0 range (0.29-0.35), a world away from the intact
   policy's 0.090. **GenPPL simultaneously gets WORSE (more honest) under
   every intervention** (clean PPL 123→266-395, FLM PPL 125→240-256) —
   this is exactly what should happen if the intact policy's "good" GenPPL
   was never a real quality improvement, only a reward-hacking artifact
   that these interventions specifically disable.
4. **`random_position` is the single most informative result**: it leaves
   the policy's own learned mask-SIZE (`m`) completely intact — the ONLY
   thing changed is which specific optional positions within that same
   budget get committed, replaced with a uniform-random choice. That this
   alone restores TTR to 0.293 means the collapse is not really about *how
   many* tokens the policy commits per round — it is almost entirely about
   *which specific candidates* it is choosing, driven by their embeddings.

A second, optional native-ranked-regrouped-into-85-ordered-groups control
(logging native's own reveal order's group sizes under the P14a H85
schedule) was **not implemented** — it requires extracting the native
planner's internal reveal order from `model.generate()`, which was not
reached in the time available for this report. This is an explicit,
reported gap, not a silent omission; it does not change the conclusion
above, which rests entirely on the step-0-vs-step-1500 and
intervention-vs-intact comparisons.

### N=150 confirmation

Per spec, the native, W=16/W=32 step-0 prior (H=85), the matched learned
arm (step-1500, W=32, H=64), and the most informative intervention
(`random_position`) were scaled to N=150 for confirmation. Zero empty
decodes, all 150/150 samples scored, across all 5 arms.

| Arm | mean NFE | Clean PPL | FLM PPL | h | rep4 | **TTR** | repeated-unigram |
|---|---|---|---|---|---|---|---|
| native (reference) | 1359.4 | 157.2 | 109.6 | 0.877 | 0.0025 | **0.187** | 0.431 |
| P14c step-0 prior, W=16, H=85 | 1254.8 | 185.9 | 131.4 | 0.872 | 0.0009 | **0.175** | 0.446 |
| P14c step-0 prior, W=32, H=85 | 1235.2 | 317.6 | 236.2 | 0.856 | 0.0007 | **0.162** | 0.487 |
| **P14c step-1500 (trained), W=32, H=64** | 874.8 | 116.5 | 119.3 | 0.790 | 0.0004 | **0.038** | 0.729 |
| step-1500, random feasible positions at learned size | 974.8 | 345.6 | 266.1 | 0.853 | 0.0005 | **0.156** | 0.502 |

**N=150 fully confirms the N=32 pattern** (absolute TTR values shrink for
every arm at larger N, as expected for a type-token ratio, but the GAP is
if anything starker): every healthy/untrained/intervened arm clusters at
TTR 0.156–0.187; the intact trained policy sits far below at 0.038 — a
>4× gap. `random_position` alone, changing nothing but which optional
candidates fill the policy's own chosen commit size, lifts TTR back to
0.156 (within the healthy cluster) while GenPPL simultaneously degrades
from 116.5/119.3 to 345.6/266.1 — the same honest-worsening signature seen
at N=32, now confirmed at full scale.

## 5. What the agent sees: proposal vs. commitment, and flow confidence

### Proposal vs. commitment (`scripts/eval/p14d_proposal_commitment_analysis.py`, N=40 episodes, step-1500, H=64, W=32)

Directly confirms the mechanism the ablation isolated: **the generator
itself proposes common tokens (top-100 frequency list) 51.5% of the time
across all eligible candidates — close to the natural baseline rate — but
the trained policy's actual COMMITTED tokens are 73.1% common**, a
deliberate upward shift, not an inherited one. Acceptance rate by category
(discretionary rounds only, mandatory positions excluded from all
preference estimates): common-token proposals are accepted at **24.7%**,
rare-token proposals at only **9.6%** — a 2.6× disparity. Selection odds
further increase in the highest-confidence bin (`top1_prob≥0.99`,
near-frontier, medium-budget): up to 25.6% acceptance, consistent with
(but not solely explained by — see below) legitimate high-confidence
preference. Per-sequence mean normalized entropy among discretionary
decisions: 0.140 ± 0.020 — low and consistent across sequences, i.e. this
is a systematic policy-wide preference, not a few outlier sequences.

### Flow confidence (`scripts/eval/p14d_flow_confidence_analysis.py`, 20 held-out LM1B sequences, 5 reveal fractions, calls {4,8,12,14,16})

**Protocol note (explicit limitation)**: used left-to-right prefix reveal
against REAL held-out tokens, not the literal Stage-1 `ranked_first_hitting_grid`
order (not reimplemented here for time reasons) — correctness is still
checked against genuine ground truth, independent of that caveat.

| call | n | top1 accuracy | mean top1 prob | median top1 prob | frac ≥0.99 | frac ≥0.999 |
|---|---|---|---|---|---|---|
| 4 | 2820 | 5.6% | 0.125 | 0.087 | 0.9% | 0.7% |
| 8 | 2820 | 5.5% | 0.123 | 0.084 | 1.0% | 0.8% |
| 12 | 2820 | 3.7% | 0.348 | 0.246 | 2.3% | 1.1% |
| 14 | 2820 | 2.9% | 0.667 | 0.830 | 33.2% | 24.1% |
| 16 (final) | 2820 | **2.9%** | **0.743** | **1.000** | **66.8%** | **64.6%** |

**Confidence saturates while accuracy against true held-out continuations
falls**: by the final call, two-thirds of all candidates report >0.99
confidence while only 2.9% actually match the real held-out token (a valid
alternative word can of course differ from the one reference token — this
is not necessarily "wrong," but it does mean raw top-1 agreement
undersells true quality to some degree; the SATURATION pattern is the
finding, not the absolute 2.9% number). `mean_confidence_when_correct`
(0.936) and `mean_confidence_when_incorrect` (0.737) still show *some* gap
at the final call, but it has compressed enormously from calls 4-8 (0.338
vs 0.112 — a 3× gap) to near-ubiquitous high confidence regardless of
correctness.

**Repeated-independent-noise-draw check** (5 sequences, reveal
fraction=0.5, 8 independent noise draws each, final call only): mean
reported endpoint confidence 0.767, but mean draw-to-draw agreement only
20.5%, and the MODE across 8 draws matches true ground truth only 3.75% of
the time. **The flow endpoint's own softmax probability does not estimate
the true marginal probability over initial noise** — it is a confident,
poorly-calibrated point estimate, not a meaningful posterior.

**Synthesis**: `top1_prob` (confidence) is one of the 12 scalar features
the policy's input explicitly includes, and the proposal/commitment data
shows the policy's acceptance odds climb sharply with it. Combined with
the finding that this same confidence feature saturates and decouples from
true correctness by the calls the policy actually sees it at, a
plausible — though not separately isolated as its own controlled
intervention here — contributing mechanism is: the policy learned to treat
saturated, miscalibrated confidence as a cheap, always-available "this is
safe to commit" signal, which correlates strongly with common/frequent
tokens (the same tokens GPT-2 itself finds most locally predictable),
closing a loop between an unreliable observation feature and an exploitable
reward.

## 6. Tests

New P14d tests (CPU-only, 37 total): `test_p14d_h85_seed_helper.py` (14),
`test_p14d_h85_mask_feasibility.py` (4), `test_p14d_interventions.py` (10),
`test_p14d_instrumentation.py` (5), plus the GPU-based parity check and
H85-sweep scripts (not pytest-wrapped, run directly as reported above). All
37 new tests pass.

Full repo suite (`pytest tests/ -q`, includes every P11/P12/P13/P14/P14a/P14c
test alongside the 37 new ones above): **478 passed, 26 skipped, 0 failed**
(skips are pre-existing, unrelated to this work — environment-gated GPU/MAUVE
tests). Zero regressions anywhere in the repo from the H85 seed-helper fix,
the confidence-probe instrumentation, or the three embedding interventions.

## 7. Diagnosis — evidence vs. hypothesis, explicitly separated

**Observed, directly measured**:
- The reward function rewards exactly the kind of frequency-narrowing
  collapse the policy converges to; the entropy-floor penalty is too weak
  relative to the GPT-2 NLL gains available from it (Section 1).
- GenPPL improvement and MAUVE collapse move in lockstep at every
  checkpoint — no checkpoint is "secretly fine" (Section 2).
- Train/eval infrastructure (serial vs. pooled) is bit-identical; not a
  contributor (Section 3).
- The untrained policy is healthy at every tested W and at the OUT-OF-DISTRIBUTION
  budget H=85; the trained policy is equally collapsed at both its trained
  budget (H=64) and the extrapolated one (H=85) (Section 4).
- Disabling, scrambling, or overriding only the POSITION-selection part of
  the trained policy's behavior (keeping its own learned commit-size)
  nearly fully restores healthy lexical diversity, while GenPPL gets
  honestly worse (Section 4) — directly implicating candidate-embedding-driven
  position selection, not budget/window mechanics, as the collapse's
  proximate cause.
- The trained policy commits common tokens at a substantially higher rate
  than even the generator itself proposes them, with a 2.6× acceptance
  disparity between common and rare proposals (Section 5).
- The confidence feature available to the policy is severely miscalibrated
  and saturates by the final solver calls, confirmed independently via
  held-out ground truth AND repeated-noise-draw disagreement (Section 5).

**Hypothesis, not separately isolated here**: that the saturated confidence
feature specifically (as opposed to the embedding/position-identity
pathway, which WAS isolated) is a primary causal driver of the common-token
preference, rather than merely correlated with it. The embedding
interventions change the policy's ENTIRE basis for distinguishing
candidates (confidence features were never removed in any of the three
interventions), so this report cannot cleanly separate "confidence-driven"
from "identity-driven" preference — only that removing/scrambling identity
information is sufficient to mostly fix it.

**Not run / explicit gaps**: the native-ranked-regrouped-85-group secondary
control (Section 4); literal Stage-1 `ranked_first_hitting_grid` reveal
order for the flow-confidence analysis (Section 5, used left-to-right
prefix reveal instead); MAUVE for ablation arms (GenPPL + lexical
diagnostics were judged sufficient given the ablation's effect sizes are
large, not borderline).

## 8. Recommendation

Per the decision rules:

- **Native/serial-worker parity passed** — no fix-and-repeat needed there.
- **Step-zero W=32 policy is NOT unhealthy relative to W=16** (0.308 vs
  0.330 TTR, a modest gap, not the "W32 poor, W16 healthier" case the
  decision rule anticipates) — this branch of the decision tree does not
  apply; no W-based pilot preference is indicated by this data.
- **Learned selection disproportionately favors common tokens — directly
  confirmed** (Section 5: 73.1% vs. 51.5% committed-vs-proposed common
  fraction, 2.6× acceptance disparity). Per the spec's own rule for this
  exact finding: **propose a fresh scalar-only residual MLP pilot** —
  confidence, position, and budget features only, no candidate token
  embeddings at all — preserving the existing generate-then-commit
  mechanism and adaptive mask size exactly as implemented. Compare against
  a fresh embedding-enabled control trained at the same W, H, reward, seeds,
  and update count, to confirm the scalar-only variant does not reproduce
  the same collapse.
- **Given the flow-confidence saturation finding, additionally test
  informative INTERMEDIATE confidence features (e.g. the call-8 or call-12
  probe, which still showed a 3× real confidence gap between correct and
  incorrect) as an alternative or supplement to the saturated final-call
  confidence feature**, per the spec's own rule for saturated endpoint
  confidence.
- **The reward itself should also be flagged**: Section 1 already showed
  the entropy-floor reward quantitatively under-penalizes this exact
  failure mode. Per spec, any revised reward must be evaluated OFFLINE
  against saved good (native/local/step-0) and bad (step-1500) samples
  before being used in a new training run, to confirm it would not again
  rank the degraded samples above healthy ones.

**Proposed 100-update pilot** (not launched in this report, per the
explicit scope boundary): train the scalar-only residual MLP variant
described above for exactly 100 GRPO updates, same W=32/H∈{32,64} schedule,
same `lm1b_quality_entropy_floor` reward (re-verified offline first per
the rule above), same seeds as P14c's own first 100 updates where
reproducible, with periodic (every 20-25 updates) TTR/concentration/rep4
logging identical to this report's Section 1 methodology — specifically so
any early re-emergence of the same collapse signature (TTR trending toward
the 0.05-0.09 range while reward climbs) is caught within 100 updates
rather than after a full 1500-update run. Do not scale beyond 100 updates,
and do not launch this pilot, within the scope of this report.
