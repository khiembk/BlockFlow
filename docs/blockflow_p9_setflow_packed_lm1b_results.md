# P9: SetFlow -- standalone implementation and training runbook (25M, 100k)

**Status as of this writing: implementation, correctness gates, and the GPU
smoke run are complete; the authorized fresh 100k-update run is in progress
(launched, confirmed stable past the first ~300 steps). This document will
be updated with the full 10k-100k results table once all ten milestones are
evaluated.**

Base revision: `cdfa3f88e95edad6d5fb65c72a946b1b14b1a3a0` (P8, "repair entropy
evaluation protocol"). Working tree was clean at the start of this task.

## 1. What this is

SetFlow recovers the SW-SetDLM singleton conditional training mechanism (Set
Diffusion, Arriola & Kuleshov, arXiv:2607.01775, Secs 3-5/Eq. 9), adapted to
this repo's Gaussian-to-one-hot continuous VFM (`AdaptiveBlockFlow`'s
mechanism, unchanged and untouched), trained on **packed** LM1B (every
position a real token, not padding) with FLM's decoding-error time
reparameterization (arXiv:2602.16813, Sec 4.1/Eq. 22) as the network's time
conditioning. This is a combined improved recipe (new data + new
conditional-training mechanism + FLM-compatible time), not an isolated
ablation against the old `AdaptiveBlockFlow` checkpoints -- those, and their
data, are completely unmodified by this work.

## 2. Code changes

New files, none touching existing BlockFlow/SetDLM code paths:

| File | Contents |
|---|---|
| `src/denoiser/setflow.py` | `SetFlowConfig`, `SetFlow` (dense dual-copy singleton training, `_prepare_inputs`/`_backbone_forward`/`_compute_loss`; `generate()` implementing Sec 6.2's ranked-first-hitting-grid replay via `_solve_candidates`, Sec 6.3) |
| `src/denoiser/setflow_order.py` | Pure order/mask/planner helpers: `sample_singleton_order`, `build_dual_copy_keep_mask`, `build_generation_keep_mask`, `assign_reveal_bins`, `plan_ranked_first_hitting_grid` -- all deterministic-unit-tested independent of any model |
| `src/backbone/dit_continuous.py` | New `ContinuousDIT.run_mixed_hidden` method: runs the transformer body on precomputed embeddings with per-position network time (`c.dim()==3`, already supported by `DDiTBlock`/`DDiTFinalLayer` unmodified). Original `forward` is byte-for-byte unchanged |
| `configs/model/setflow.yaml` | Hydra config exposing exactly the Sec 8.1 field contract |
| `scripts/data/build_setflow_packed_lm1b.py` | Canonical packer (Sec 3.1) |
| `bash_scripts/run_train_setflow_lm1b.sh` | Fresh-run launcher |
| `scripts/eval/generate_samples_setflow.py` | Strictly config-driven checkpoint loading + generation (reads the checkpoint's own saved resolved Hydra config -- never hardcodes architecture) |
| `scripts/eval/periodic_setflow_eval.py` | Milestone watcher (150 samples + gen_ppl per 10k-step checkpoint) |
| `tests/test_setflow_order.py`, `tests/test_setflow.py` | Correctness gates, see Sec 4 below |

`AdaptiveBlockFlow`, `SetDLM`, `src/denoiser/time_reparam.py`
(`TimeReparam`, reused unchanged), and `src/noise_schedule/noise_schedules.py`
(`StaggeredNoise`, reused unchanged) are not modified.

## 3. Data audit (Sec 3) -- existing cache found non-compliant, new cache built

**Finding:** the repo's existing "wrapped" caches
(`lm1b_{train,test}_bs128_wrapped.dat`, both the `hf_cache/datasets/` and
`datasets/lm1b/` copies) use **CLS (101) as BOTH the fixed start token AND
the inter-sentence delimiter** -- confirmed by direct inspection, not
filename inference: 50/50 sampled rows have `first_id == last_id == 101`,
and decoded text shows `[CLS] sentence one . [CLS] sentence two . [CLS] ...`
with **zero SEP (102) tokens appearing as delimiters**. This does not meet
Sec 3's required canonical convention (CLS only at position 0, SEP as the
distinct interior sentence boundary) -- a new cache was built rather than
reusing or silently reinterpreting the existing one.

**New canonical packed cache** (`scripts/data/build_setflow_packed_lm1b.py`,
exact Sec 3.1 pseudocode: tokenize with `add_special_tokens=False`, append
SEP after each sentence, chunk the resulting token stream into
`[CLS] + 126 interior ids + [SEP]` rows, drop only the final sub-126-token
remainder):

| split | raw sentences | packed rows | remainder dropped | wall clock |
|---|---|---|---|---|
| train | 30,301,028 | 7,103,484 | 85 ids | 1020s |
| test | 306,688 | 71,985 | 124 ids | 10.7s |

Paths: `/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_{train,test}_bs128_packed_setflow.dat`,
each with a sidecar `.provenance.json` (raw-shard sha256 fingerprint,
tokenizer, BOS/EOS ids, counts, wall clock).

**Audit (1500 randomly sampled rows per split, both splits):**

| | train | test |
|---|---|---|
| rows with length != 128 | 0 | 0 |
| rows with any attention_mask != 1 | 0 | 0 |
| rows with `input_ids[0] != CLS` | 0 | 0 |
| rows with `input_ids[-1] != SEP` | 0 | 0 |
| mean valid targets (must be 127) | 127.0 | 127.0 |
| mean interior SEP (sentence-boundary) count | 5.23 | 5.28 |
| mean raw unigram entropy (nats) | 4.337 | 4.336 |

The mean entropy (~4.34 nats) lands almost exactly on FLM's own reported
real-LM1B reference (~4.31 nats) -- strong independent confirmation the
packing is behaving as intended (dense real text, not degenerate repetition
or leftover padding).

**Packed held-out human-text reference GenPPL** (150 real rows,
`skip_special_tokens=True` decode, same gpt2-large scorer as generation
eval): **gen_ppl = 74.37** (mean_nll 4.309). This is the correct "packed
human baseline" for Sec 9's comparison table -- NOT the old P8 unwrapped
baseline, and not directly comparable to it (unwrapped rows are short,
heavily-padded single sentences; packed rows are full 128-token multi-sentence
chunks).

## 4. Correctness gates (Sec 7) -- all required gates pass

Full existing suite: **226 passed, 0 failed** (includes 26 new SetFlow
tests), no regressions to `AdaptiveBlockFlow`/`SetDLM`/P4-P8 tests.

| Gate | Covered by | Result |
|---|---|---|
| 1. permutation/first-hitting parity | `tests/test_setflow_order.py::TestSampleSingletonOrder` | pass -- position 0 always first, every target exactly once, tie-stable |
| 2. mask quadrants + toy permutation, SDPA polarity | `TestBuildDualCopyKeepMask`, incl. exact reproduction of the spec's own 9x9 L=5 worked example | pass, bit-exact |
| 3. non-vacuous leakage test | `tests/test_setflow.py::TestNonVacuousLeakage` (weights/gates explicitly broken off zero-init first, matching the gate's own "(nonzero weights/gates)" requirement) | pass -- future-clean and sibling-noisy perturbations provably don't leak; earlier-context perturbation provably does change output |
| 4. batched vs. independent-per-query forward parity | `TestBatchedVsIndependentForwardParity` | pass to `atol=1e-4` after fixing an off-by-one in the verification harness itself (noisy query `j` sees clean ranks `0..j`, not `0..j+1`) |
| 5. FLM LUT numeric parity | `tests/test_time_reparam.py` (pre-existing, `TimeReparam` reused unchanged -- not re-derived) | pass |
| 6. order/rank-window parity + Sec 6 scripted trace | `TestPlanner::test_spec_scripted_trace` (exact reproduction of the spec's `[3,1,4,2,5]`/bins `[10,10,11,11,11]`/max_window=3 -> `[[3,1],[4,2,5]]` example), plus union/no-duplicate/max-window-respected property tests over 2000 random draws | pass, bit-exact on the scripted example |
| 7. checkpoint loading, config-driven | `tests/test_setflow.py::TestCheckpointRoundTrip` (tiny) + real end-to-end check below | pass |
| 8. metric unit tests, empty/invalid handling | reuses existing `tests/test_token_diversity.py` (22 tests, unchanged) | pass |
| 9. GPU training smoke (real data, real GPU) | see below | pass |

**Bugs the tests themselves caught (fixed before trusting the implementation):**
- Gate 4's own verification harness had an off-by-one (used clean ranks
  `0..j+1` instead of `0..j` as the independent-forward prefix) -- caught by
  a genuine ~0.08 absolute / 2.3x relative logit mismatch, not a tolerance
  artifact.
- `DenoiserConfig.__init__`'s `tokenization_config` logic silently overrides
  any explicitly-passed `bos_token_id`/`eos_token_id`, and bert-base-uncased
  has no true BOS/EOS token -- the repo's generic fallback aliases BOTH to
  SEP (102), which surfaced as a real training-time crash ("requires
  input_ids[:,0] == bos_token_id (102)") on the first real-data smoke run.
  Fixed by having `SetFlowConfig` unconditionally pin `bos_token_id=101`,
  `eos_token_id=102` after `super().__init__`, matching the spec's own
  explicit instruction not to trust the generic tokenizer-derived config here.
- `~composer/loggers` (Hydra defaults-list removal syntax) breaks
  `train_discrete_denoiser.py`'s own `cfg.composer.loggers is not None`
  check with `ConfigAttributeError: Key 'loggers' is not in struct`; fixed
  by overriding the value to `composer.loggers=null` instead (a value
  override, not a defaults-list removal) -- needed because wandb's API key
  is currently invalid on this cluster (401 on login verification, happens
  even under `WANDB_MODE=disabled` since composer's `WandBLogger` calls
  `wandb.login()` explicitly). `DISABLE_WANDB=true` is the launcher's
  default; override to `false` once credentials are fixed.

### GPU smoke run (Sec 7.9)

200 steps, real packed data (both the 71,985-row packed test split as train
data standalone for ssmoke training, and the full real packed train/test
caches for the main run), single H100, `global_batch_size=32,
micro_batch_size=16`:
- Finite loss throughout (7.03-7.9 range, noisy at this tiny step count but
  no NaN/Inf), checkpoints saved at ba100/ba200 (not deleted --
  `save_num_checkpoints_to_keep=-1` confirmed working), internal eval ran
  cleanly (Loss/NLL/BPD/Perplexity/Entropy all finite).
- **Real end-to-end checkpoint-load + generation check** (gate 7 and 9's
  strongest form): loaded `ep0-ba200-rank0.pt` via
  `generate_samples_setflow.py`'s config-driven loader (reads
  `.hydra/config.yaml`, zero missing/unexpected state-dict keys), generated
  3 samples at `num_flow_steps=4`: 0 empty decodes, mean NFE/sample = 336
  (84 outer solves x 4 inner steps) -- closely matching the spec's own
  independent NumPy simulation estimate of ~85.1 outer solves/sample at the
  real `num_flow_steps=16` configuration, cross-validating the planner
  implementation. Output text is (expectedly, at 200 steps) incoherent word
  salad -- no crashes, no garbage/control tokens, finite diagnostics
  (entropy ratio 0.85).

This smoke run is a separate, disposable run (`setflow_p9_smoke`) --
distinct from the fresh 100k run below, per the spec's own instruction not
to reuse smoke weights.

## 5. Config / launch (Sec 8.1)

- Architecture: hidden_size=256, num_layers=8, n_heads=8, vocab_size=30522,
  `continuous_embedding_type=shared_linear` (same validated shape as the old
  AdaptiveBlockFlow 100k-150k run) -- **23.7M parameters** (printed by the
  real launch log, matches the ~23.7M figure cited throughout the P8 audit).
- `ordering_horizon=128, desired_window=4, max_window=8, order_grid_steps=128,
  num_flow_steps=16, flow_time_schedule=flm_decoding_error,
  flow_time_conditioning=tau, planner=ranked_first_hitting_grid`.
- Optimizer: LR 3e-4, AdamW (repo defaults), 2500-update warmup, cosine decay
  to zero at 100k (same policy as the prior resolved small-model run,
  adapted decay horizon).
- Effective batch 512 = micro 64 x 1 device x grad_accum 8 (single-GPU --
  see resource note below).
- `save_interval=eval_interval=10000ba`, `save_num_checkpoints_to_keep=-1`
  (critical override; the old launcher's default of 1 would have deleted
  every milestone but the last).
- Run dir: `/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/setflow_p9_lm1b_packed_25m_100k_seed1234`
  (does not touch `blockflow_best_sharedlinear_100k`, the old run's dir).
- seed=1234.

**Resource note (deviation from the original 2-GPU assumption, disclosed
rather than silently substituted):** at launch time, GPU 0 was saturated by
another user's unrelated job (~47GB/81GB, 100% util) and GPU 1 was free.
The fresh 100k run was launched on GPU 1 alone
(`NUM_VISIBLE_DEVICES=1`). Measured early-run throughput: ~0.36s/batch ->
estimated **~10 hours wall clock for the full 100k updates** on this single
H100. The periodic milestone-eval watcher runs concurrently on GPU 0's free
headroom (`CUDA_VISIBLE_DEVICES=0`, ~34GB free there) to avoid contention
with the training GPU.

## 6. Results (10k through 100k) -- IN PROGRESS

The periodic watcher (`scripts/eval/periodic_setflow_eval.py`, 150 samples/
milestone, seeds 1234-1383, fixed-length 128, `ranked_first_hitting_grid`
planner, 16 inner flow steps) is running and will populate this table as
each milestone's checkpoint is saved and scored. Results land under
`results/p9/step_00XXXXX/` (per-milestone `samples.json`/`ppl.json`) and
`results/p9/manifest.json` (aggregate).

**Generation speedup:** `SetFlow.generate` is single-sample-only by design
(Sec 6.2), so the 150-sample eval was initially a ~55-minute-per-milestone
serial bottleneck on GPU 0's otherwise-idle capacity. Added
`generate_samples_setflow_parallel`/`--num-workers` (fans independent
`generate()` calls across N processes on the same GPU, each loading its own
copy of the ~24M-param model -- no change to the generation algorithm
itself, purely a wall-clock optimization) and wired `--num-workers 12`
through the watcher. Measured on the real ba10000 checkpoint: 150 samples,
mean 1363.3 NFE/sample (almost exactly the spec's own independent
simulation estimate of ~1362), **747.8s wall clock** with 12 parallel
workers vs. the ~55min/~3300s serial estimate -- about 4.4x faster. Two
real bugs were caught and fixed getting here: the watcher's subprocess
launch used the bare string `"python"` (resolved to the wrong environment
outside the conda env, `ModuleNotFoundError: No module named 'hydra'`) --
fixed to `sys.executable`; a stale completed/failed manifest entry can make
a liveness check return instantly on OLD data if it isn't also compared
against the file's mtime -- this bit the live monitoring exactly once, not
the eval pipeline itself.

**MAUVE** (added after the fact, Sec 9's own caveat applies -- N=150 is a
screening signal, not a precise ranking criterion): computed with
`scripts/eval/robust_mauve_bootstrap.py` against a dedicated packed-LM1B
reference (`scripts/eval/build_lm1b_mauve_reference.py`, 150 held-out packed
rows x 5 bootstrap subsets, `bert-base-uncased` decode with
`skip_special_tokens=True` -- matching the generated-sample side exactly, to
avoid `robust_mauve_bootstrap.py`'s own auto-build path's known pitfall of
decoding BERT ids through GPT-2's vocab or leaving literal `[CLS]`/`[SEP]`
text only on the reference side).

| step | GenPPL | MAUVE (mean +/- std, 5 subsets) | raw entropy | decoded entropy/length | repeat-1/2/4 | special-id frac | NFE | wall clock | train CE |
|---|---|---|---|---|---|---|---|---|---|
| 10000 | 147.23 | 0.0042 +/- 0.0003 | 3.429 (ratio 0.707) | -- | 0.646/0.092/0.0008 | 0.002 | 1363.3 | 747.8s (150 samples, 12 parallel workers) | internal held-out Loss 8.32 / Perplexity 4102 |
| 20000 | 311.71 | 0.0062 +/- 0.0010 | 3.769 (ratio 0.777) | -- | 0.474/0.114/0.012 | -- | 1363.3 | 743.7s | -- |
| 30000 | 266.65 | 0.0430 +/- 0.0107 | 4.198 (ratio 0.865) | -- | 0.368/0.030/0.0002 | -- | 1363.3 | 745.1s | -- |
| 40000 | 217.75 | 0.1881 +/- 0.1214 | 4.191 (ratio 0.864) | -- | 0.364/0.033/0.0002 | -- | 1363.3 | -- | -- |
| 50000 | 194.34 | 0.2560 +/- 0.0904 | 4.203 (ratio 0.866) | -- | 0.354/0.036/0.0006 | -- | 1363.3 | 743.9s | -- |
| 60000 | 187.66 | 0.3734 +/- 0.1103 | 4.211 (ratio 0.868) | -- | 0.347/0.036/0.0005 | -- | 1363.3 | 744.2s | -- |
| 70000 | 189.86 | 0.5461 +/- 0.1087 | 4.211 (ratio 0.868) | -- | 0.347/0.037/0.0003 | -- | 1363.3 | 749.3s | -- |
| 80000 | 193.31 | 0.3537 +/- 0.1057 | 4.213 (ratio 0.868) | -- | 0.344/0.037/0.0007 | -- | 1363.3 | 748.0s | -- |
| 90000 | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| 100000 | -- | -- | -- | -- | -- | -- | -- | -- | -- |

**Packed held-out human baseline (reference, already measured, Sec 3):**
GenPPL 74.37, raw unigram entropy ~4.34 nats (ceiling log(128)=4.852).

## 7. Interpretation -- deferred until results land

Not written yet -- per the spec's own instruction, no claim about SetFlow's
eventual GenPPL/entropy is made before actual measurements exist. This
section will assess, once populated: whether packed-data + dense singleton
conditioning narrows the entropy/length gap identified in P8 (native
generation was length-capped by the OLD unwrapped training data's own short
mean valid length, 27.5 tokens -- SetFlow's packed data has no such cap,
every row is a full 128 supervised positions) without the repetition
increase P8 observed when forcing length past what short-sentence training
had taught; and whether the equal-length-window degradation pattern P8
found (entropy 2.657 -> 2.357, bigram repeat 0.13% -> 8.07% across
positions 1-16 vs 97-112) recurs or resolves.

## 8. Acceptance checklist

- [x] Original legacy checkpoint and discrete SetDLM still functional (no
      changes to `setdlm.py`/`blockflow.py`/their configs; full existing
      suite still green).
- [x] New architecture has ~25M parameters (23.7M) and passes non-vacuous
      correctness tests.
- [x] Packed data and BOS/EOS semantics verified; exactly 127 valid
      predictions per packed row (1500-row audit, both splits, 0 violations).
- [x] Dense singleton CE with correct reveal-order mask (bit-exact toy-
      example match + batched-vs-independent numerical parity).
- [x] FLM u/t parity, consistent u conditioning for new model, physical
      Euler delta; independent reveal ordering.
- [ ] Full 100,000 updates, retained 10 checkpoints, 150 attempts each =
      1,500 primary generated samples. **In progress** (training launched,
      stable; ETA ~10h on the single available GPU).
- [ ] Complete, honest saved metadata/results and code/config documentation.
      **In progress** (this document; will be completed once results land).
- [x] No new 150M run or unrequested experiments; no automatic git push
      (nothing has been pushed in this task).
