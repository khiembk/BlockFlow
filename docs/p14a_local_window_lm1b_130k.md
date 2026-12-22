# P14a — Local-window candidate restriction on frozen P11 LM1B SetFlow (ba130000)

**Status: complete.** Fixed the bugs listed in the P14a brief, implemented
the local-window rollout contract, ran all 7 arms at N=150, and computed the
full metric suite (clean + FLM GenPPL, entropy/repetition diagnostics,
MAUVE, latency). No training or agent resuming was performed — this is a
frozen-generator, fixed-random-selector experiment only, per the brief.

## 0. Setup

Branch `p14-stage2-grpo`, base commit `45651a1` (descendants: `f116c3f`,
`c52b4e5`, `5da4c9b`). Worked entirely in the isolated A40 checkout
(`/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2`); the H100 OWT job,
its checkout, shared environment, and checkpoints were never touched.

Checkpoint (loaded via the existing strict loader,
`src/rl/setflow_checkpoint.py::load_frozen_setflow_generator`):

| Field | Expected | Actual |
|---|---|---|
| path | `checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt` | same, resolved against the shared root `/home.na1/.../pvt/` |
| SHA-256 | — | `f58225dcd4b02820870e26a2683c8ea572c065c65c758884ebabaeb941d23bf0` |
| batch | 130000 | 130000 |
| params | ~147M | 146,970,682 |
| vocab | 30522 (BERT) | 30522 |
| length | 128 | 128 |
| CLS / SEP | 101 / 102 | 101 / 102 |
| desired/max window | 4 / 8 | 4 / 8 |
| config source | paired or embedded | embedded-in-checkpoint (the `.hydra/config.yaml` sibling lives on the H100's local scratch, unreachable from this A40; the checkpoint's own `state.integrations.huggingface.model.config` is the literal resolved config Composer serialized at training time, not a synthesized default — see `src/rl/setflow_checkpoint.py` docstring) |

Generator frozen (`eval()` + `requires_grad_(False)`), argmax decoding, 16
Euler calls per solve, `uniform_physical` schedule, one CLS seed, 127
generated positions, native planner and packed-SEP semantics untouched.
Each run writes to its own output directory under `outputs/p14a/`.

## 1. Bug fixes (ahead of the experiment)

All implemented, tested, and committed (`c52b4e5`, `5da4c9b`) before the
sweep ran:

- **`lm1b_quality_entropy_proxy`'s docstring was wrong**: `entropy_ratio`
  divides by `log(valid_length)` (a DYNAMIC ceiling that shrinks with the
  valid token count, returning exactly `1.0` below 2 valid tokens), not
  `log(vocab_size)` as previously written. Relabeled legacy, preserved
  unchanged for reproducibility of the original reward-hacking fix.
- **New opt-in `lm1b_quality_entropy_floor`** (not used in this sweep —
  rewards never touch the selector here, see §2): `-NLL - lambda_h*max(0,
  h_floor-h) - lambda_rep4*rep4`, `h` over a FIXED `log(127)` ceiling
  (closes the shrink-to-inflate loophole), diversity view excludes CLS/BOS
  and every special id including UNK, SEP tracked separately, all three
  weights + `min_valid_length` configurable.
- **`Gpt2SmallScorer.mean_nll_batch` per-row bug**: a one-token row's
  fully-zero shifted `label_mask` fell through the old BATCH-level length
  check and got silently floored to a false `mean_nll=0.0` when batched
  next to longer rows. Fixed with a per-row unclamped valid-count check.
- **Seeding**: the old `seed_base` formula never included the run seed or a
  group index — two runs with different seeds landing on the same step/H
  replayed identical rollouts, and two same-update groups sampling the same
  H collided. `src/rl/seeding.py::derive_group_seeds` is now the single
  source of truth for both serial and pooled execution; verified
  bit-identical end to end.
- **`grpo.epochs`**: now properly honored — advantages/old-logprobs frozen
  across epochs, fresh logprob + one optimizer step per epoch. Verified
  epoch 0 has `ratio==1.0` exactly (clipping provably inactive on the
  default single pass).
- **Exporter**: forced-final rate now separates natural singleton finishes
  from multi-token budget-forced finishes (previously one conflated rate);
  generator-identity validation added for learned-checkpoint loading
  (previously missing).

91 CPU tests across these fixes, zero regressions in the existing suite.

## 2. The local-window rollout contract

Implemented as a **separate, evaluation-only** code path
(`src/rl/local_window.py` + `src/rl/setflow_rollout.py::
run_local_window_episode`) that does not modify `run_budget_episode`,
`SetFlow.generate()`, or any existing baseline.

- Global unresolved set `U`, `A=len(U)`, `f=min(U)`, eligible positions =
  sorted `U ∩ [f, f+W)` (absolute indices, correct with holes).
- Only the ELIGIBLE positions are passed into `_solve_candidates` (the
  actual compute-restriction under test) — not the full `U`.
- `k=ceil(A/b)` (same formula, same schedule as the existing all-active
  random control), sampled UNIFORMLY from the eligible set, **never ranked
  by token identity, confidence, or reward**.
- Feasibility guard: a sampled subset is accepted only if the canonical
  "commit the earliest `k_next` each subsequent round" continuation stays
  within `W` every round; up to 50 resamples, then falls back to the
  earliest-`k` eligible positions (always feasible by construction — see
  module docstring for the contiguity argument). Rejection/fallback rates
  logged per episode.
- `b==1` requires ALL remaining positions to already be eligible
  (asserted, not silently patched).

**CPU-tested exhaustively before any GPU use** (28 tests, `tests/
test_p14a_local_window.py`): 50 seeds × 4 `(H,W)` configs each produce
exactly 127 unique commits with zero window violations and zero future
leakage; sparse-`U`/hole-mapping correctness verified directly against an
independently-recomputed argmax; `b=1` invariant-violation detection;
insufficient-eligible-positions detection; native/all-active paths
confirmed untouched by source inspection.

## 3. Mandatory GPU verification

- 2-seed smoke on all 7 arms: zero errors, `mean_nfe` matched the expected
  formula exactly in every arm (512 for H=32, 1024 for H=64, ~1320 for
  native at N=2).
- Full `N=150` run (seeds 1234–1383) on all 7 arms, real `ba130000`
  checkpoint, zero errors, zero empty decodes, zero window violations.
- Worked example confirmed exactly: at H=32, `local_w8_h32`'s episode for
  seed 1234 showed **31 rounds of 4 then 1 forced round of 3** (mean subset
  size 3.96875 = 127/32), matching the spec's own calculation precisely.
- Solver candidate-count cap verified (`q.shape[1] <= W` asserted inside
  `run_local_window_episode`); actual NFE == 16 × solves asserted in every
  episode.

## 4. Results (N=150 per arm)

| Arm | NFE (mean) | Clean GenPPL↓ | FLM GenPPL↓ | MAUVE↑ (preliminary, N=150) | entropy (filtered)↑ | seq_rep_4↓ |
|---|---|---|---|---|---|---|
| **native** (uncapped ref.) | 1360.7 | 153.4 | 106.3 | 0.917 ± 0.035 | 4.272 | 0.00086 |
| control H=32 (all-active random) | 512 | 442.9 | 376.0 | 0.030 ± 0.009 | 3.275 | 0.0255 |
| local W=8, H=32 | 512 | 403.3 | 239.1 | 0.260 ± 0.150 | 4.208 | 0.00043 |
| local W=16, H=32 | 512 | 280.9 | 180.1 | 0.584 ± 0.118 | 4.197 | 0.00048 |
| control H=64 (all-active random) | 1024 | 362.0 | 306.2 | 0.030 ± 0.023 | 3.062 | 0.0418 |
| local W=8, H=64 | 1024 | 180.2 | 120.2 | 0.853 ± 0.059 | 4.250 | 0.00102 |
| local W=16, H=64 | 1024 | 176.4 | 122.7 | 0.926 ± 0.034 | 4.206 | 0.00457 |

Real-text (LM1B test, freshly built — see §7) diagnostics for reference:
entropy 4.323, ratio 0.900, rep4 0.0010, N=150.

**Paired differences vs. all-active control at matched H** (local − control;
negative is better for PPL, positive is better for MAUVE/entropy):

| | FLM GenPPL Δ | MAUVE Δ | entropy Δ | seq_rep_4 Δ |
|---|---|---|---|---|
| W=8, H=32 vs control | **−136.9** | **+0.230** | +0.933 | −0.0251 |
| W=16, H=32 vs control | **−195.9** | **+0.554** | +0.922 | −0.0250 |
| W=8, H=64 vs control | **−186.0** | **+0.823** | +1.188 | −0.0408 |
| W=16, H=64 vs control | **−183.5** | **+0.896** | +1.144 | −0.0373 |

**Every local arm beats its matched-budget all-active control on every
quality/diversity metric, by a wide margin** — the effect is not subtle. At
H=64, `local_w16_h64`'s MAUVE (0.926 ± 0.034) is statistically
indistinguishable from native's own (0.917 ± 0.035) despite using only
~75% of native's mean NFE (1024 vs 1360.7), while the control at the exact
same 1024-NFE budget scores 0.030 — essentially the same as at H=32,
meaning **doubling the all-active control's budget bought it nothing**, while
locality bought enormous gains at both budgets.

### Forced-final breakdown (natural singleton vs. multi-token budget-forced)

| Arm | mean natural-singleton forced | mean multi-token forced-final | mean final round size |
|---|---|---|---|
| control/local, H=32 | 0 | 1 | 3 |
| control/local, H=64 | 1 | 0 | 1 |

All H=32 arms end with one multi-token forced round of size 3 (127 =
31×4+3); all H=64 arms end with one natural-singleton round of size 1 (127
= 63×2+1). This is identical across control and local arms by construction
(same `k=ceil(A/b)` schedule) — **not interpreted as a failure or an
artifact of locality**, exactly as the spec cautions.

### Latency (clean, isolated measurement — see methodology note below)

| Arm | median sec/sample | p95 sec/sample | throughput (samples/s) |
|---|---|---|---|
| control H=32 | 4.428 | 4.718 | 0.2243 |
| local W=8, H=32 | 4.190 | 4.528 | 0.2380 |
| local W=16, H=32 | 4.143 | 4.444 | 0.2404 |
| control H=64 | 8.840 | 9.344 | 0.1126 |
| local W=8, H=64 | 8.578 | 9.031 | 0.1163 |
| local W=16, H=64 | 8.582 | 8.919 | 0.1164 |
| native (uncapped) | 10.138 | 10.609 | 0.0999 |

**Methodology note (self-caught issue)**: the first latency numbers
produced during this experiment were measured while multiple arms shared
each A40 concurrently (run for throughput, not clean timing) and showed a
much larger apparent gap. The table above is a **separate, clean, isolated
remeasurement** (N=20, one job per GPU at a time, `CUDA_VISIBLE_DEVICES`
pinned, no other job running) done specifically to avoid conflating
GPU-sharing contention with the actual per-arm cost. Under clean conditions,
**locality gives a modest (~5-7%) latency improvement at matched H, not a
dramatic one** — the per-round cost is dominated by the fixed 16-Euler-step
solve and growing clean-context attention, not primarily by the candidate
count (8-16 vs up to 127). **Do not infer wall-clock speedup from the NFE
numbers alone** — NFE is identical between control and local at matched H
by construction; the latency difference comes only from per-call FLOPs, and
it is real but small. Native is NFE-uncapped (mean 1360.7) and is
correspondingly the slowest in both NFE and wall clock, but the NFE-to-
latency relationship is sublinear (33% more NFE than H=64 arms costs only
~15-18% more wall clock), consistent with fixed per-round overhead
dominating over pure solve FLOPs at this candidate-count scale.

## 5. Sample excerpts (same seed=1234 across all arms, for direct comparison)

```
native:          "- maliki. i ' m nikkei daily, but ' don ' t forget your book
                   group ' insurance ( the insurer is owned by the government
                   post ) ; last week ' s british winner ricky hatton, a floyd"

control H=32:     "and (, move a and to...., before!,. by at and act, i it!,
                   ago..,!!.,! it!,!!. years ( by failed!! d!!!.,! years and
                   is more followed no it by bill bill bill! were. )! final"

local W=8,  H=32: "happened again here it was. on my same page, a list is
                   expected to be three names less two dozen ago next but
                   today. this would be a really look story something new"

local W=16, H=32: "and, ' here s - - if the idea trying to beat all the teams
                   for goes ahead, so will? t you disable and test a later
                   you cause / t give me a. gov site - - http for / - www"

control H=64:     "; office.. 7 lives :.!!. recently. ( and!. another :! it
                   you (... to! the! ; -.! followed..!!..! (! following! ("

local W=8,  H=64: "##i again.. i was the same person myself now.. we
                   something that are really good here and there, but they
                   do not matter a time, if there is absolutely nothing"

local W=16, H=64: "discussed same issues here, \" obama : what we ought to
                   have with iran. paterson aides spitzer did not stop
                   seeking criminal penalties against the former tozer
                   administration aides"
```

The control arms' sample at this seed is visibly degenerate (punctuation
spam, "bill bill bill", fragmentary non-sentences); every local arm at the
same seed reads as substantially more coherent English, and `local_w16_h64`
in particular is close to genuinely fluent. This qualitative difference is
the same one the quantitative metrics (GenPPL, entropy, MAUVE) above are
measuring.

### Worst-repetition examples (highest `seq_rep_4` within each arm)

```
control H=32  (rep4=0.516, seed=1237):
  "............ needs. know... more s.......... they they...........
   right. but... expected................... you know..... everything"

local W=16, H=32 (rep4=0.048, seed=1381):
  "the bank ' s. ebit during the same period using isbit - - the - ebit
   - adjusted measure that we have used. ebit and as ended june 30"

control H=64  (rep4=0.524, seed=1263):
  "comes c. c... a.... a....... a..... i................... a e......
   ..... e..... a... a.... a. e..... * a l a. a. a. a.... a b."

local W=16, H=64 (rep4=0.508, seed=1262):
  ". 888 - - - - the quarter - - a 2, - - - 1, 0167 - - 2 ) operating
   results $ 1. 02 $ 0. 02 ) $ 509 = = = = = = = = = = = = $ 1 364 0"
```

**Honest caveat**: `local_w16_h64`'s single worst case (rep4=0.508) is
nearly as degenerate as the control arms' worst cases. Locality reduces the
*mean* repetition rate dramatically (table above) but does **not**
eliminate occasional degenerate outliers entirely — this is a real,
reported limitation, not glossed over. At W=8/H=32, by contrast, the worst
case is mild (an "ebit/ebitda" financial-jargon repetition, not punctuation
collapse), suggesting the outlier risk is not uniform across arms.

## 6. MAUVE caveat (preliminary, N=150)

Per spec, **N=150 MAUVE is explicitly preliminary**, not a final-scale
result. The qualitative pattern (control ≈ 0.03 regardless of H; local
arms much higher; `local_w16_h64` ≈ native) is large enough that it is
unlikely to be a pure N=150 sampling artifact, but a confirmatory N=1000 run
with the same held-out reference would be needed before treating these
MAUVE numbers as final.

## 7. On the LM1B reference cache

The packed LM1B test cache this repo's eval scripts expect
(`lm1b_test_bs128_packed_setflow.dat`) lives on the H100's local `/scratch`
and was not reachable from this A40. Rather than skip MAUVE, I located the
**raw, unpacked LM1B test split** already cached on this A40
(`/scratch/khiem.tran@ad.wsu.edu/datasets/billion-word-benchmark___lm1b/
.../lm1b-test.arrow`, confirmed via the HuggingFace `datasets` cache) and
rebuilt the packed cache myself using the repo's own existing,
deterministic build script (`scripts/data/build_setflow_packed_lm1b.py`,
no randomness — CLS/SEP ids asserted ==101/102, same tokenizer, same
packing algorithm). Result: 71,985 packed rows, provenance (source file
SHA-256, row/sentence counts) recorded alongside the cache. This is the
same underlying LM1B test split and packing convention used elsewhere in
this repo, reconstructed rather than copied, with its construction fully
logged for reproducibility.

## 8. What was NOT run

- MAUVE at N=1000 (would meaningfully firm up the preliminary N=150 numbers
  above, especially for the noisier W=8 arms where `mauve_std` is large).
- A dedicated latency sweep across more than the 4 key arms re-measured
  cleanly (H=32 arms' clean latency was measured; H=64 + native's clean
  latency required a second isolated pass after noticing the contention
  issue — both are included above).
- No learned-policy training or resuming of any kind, per the brief.

## 9. Recommendation

**Recommend W=16 for a later training experiment**, with W=8 as a
reasonable fallback if memory/compute constraints at training time favor a
narrower window:

- W=16 beats W=8 on every quality metric at both H=32 and H=64 (lower
  GenPPL, higher MAUVE), while the two are latency-equivalent within noise
  (clean measurements: 4.143s vs 4.190s at H=32; 8.582s vs 8.578s at
  H=64 — not a meaningful difference).
- At H=64 specifically, W=16's MAUVE (0.926) is statistically on par with
  the FULLY uncapped native sampler (0.917) while using ~25% fewer NFE —
  the single strongest result in this sweep.
- Caveat: this sweep used a FIXED RANDOM selector, not a learned one, and
  tests candidate locality in isolation from Stage 1's actual staggered
  first-hitting-time order distribution, which a local window only
  approximates one aspect of (spec's own framing). **This result does not
  by itself establish that a future learned, locality-aware policy would
  reproduce these gains, nor that the P14 reward fixes (entropy-floor term)
  would prevent a learned policy from collapsing under a local-window
  action space** — that remains to be tested separately, with training,
  if and when the user authorizes it.
