# BlockFlow LM1B: periodic real-checkpoint evaluation

Two distinct evaluation pipelines now run against the ongoing 120k-step LM1B
`AdaptiveBlockFlow` training job. They measure different things and must not
be conflated.

## 1. Internal training eval (pre-existing, unchanged)

Runs inside the composer training loop itself, every 4,000 steps, over the
**full** 306,688-row LM1B test set: teacher-forced Loss/NLL/BPD/Perplexity
(`src/tasks/metrics.py`) plus the newly-added `Entropy` metric
(`configs/metrics/entropy.yaml`). "Teacher-forced" means every active
position's conditioning always uses the *true* reference prefix, never the
model's own prior predictions -- this measures how well the model predicts
held-out tokens given perfect context, not how good its own unrolled
generations are.

## 2. Real checkpoint eval (new, this document)

Every **12,000** steps (a subset of the 4,000-step checkpoint saves),
`scripts/eval/periodic_real_checkpoint_eval.py` actually calls `generate()`
to produce **100** real, unconditional samples from that checkpoint, then
computes three generation-based metrics from those same 100 samples:

- **gen_ppl** (`scripts/eval/compute_gen_ppl.py`): teacher-forced NLL of the
  generated text under a separate, frozen `gpt2-large` (not the generating
  model itself -- avoids the trivial self-referential inflation of a model
  scoring its own samples as "confident"). **No existing in-repo convention
  for "gen_ppl" was found** after reading `scripts/eval/uncond_gen_ppl.py` in
  full (it computes MAUVE but contains zero perplexity/NLL/likelihood
  computation, confirmed by exhaustive case-insensitive search). This is
  therefore a new, independently-documented implementation using the
  standard external-LM-scoring convention from the diffusion-LM literature --
  **not confirmed to be numerically identical** to the historical "gen_ppl
  900-1700" figure referenced in `bash_scripts/run_train_blockflow_lm1b.sh`'s
  comments. Treat any comparison to that number as directional only.
- **Entropy at commit time** (`entropy_at_commit_positions` in
  `scripts/eval/generate_samples_blockflow.py`): the categorical entropy of
  the model's final-step `p_theta` at *exactly* the positions `generate()`
  commits that round -- the real uncertainty the model had at the moment it
  decided, computed by wrapping `model._solve_flow_round` (same technique
  already used by `tests/test_blockflow_generate_all_active.py`'s
  `_generate_with_active_counts` helper; no change to
  `src/denoiser/blockflow.py` itself). This is a genuinely different
  quantity from the internal training eval's `Entropy` metric, which is
  teacher-forced.
- **MAUVE** (`scripts/eval/robust_mauve_bootstrap.py`, pre-existing,
  untouched): bootstrapped over 5 reference subsets sampled from the real
  LM1B test set, decoded with the **correct** `bert-base-uncased` tokenizer
  (not the tool's own `gpt2` default, which would silently decode garbage
  reference text against our BERT-tokenized data -- see
  `scripts/eval/build_lm1b_mauve_reference.py`).

### Why N=100, not N>=1000, for now

MAUVE is only statistically reliable at N>=1000 (both generated and
reference sides). This was a deliberate, explicit choice: the model is
still early in training (confirmed by manual inspection of generated text
at batch 20,000 -- word-salad, no coherent grammatical structure), so
spending the ~10x compute for a "reliable" N=1000 MAUVE score on a
checkpoint already known qualitatively to be poor is not worth it yet.
N=100 here is an **acknowledged cheap diagnostic**, labeled as such in every
manifest entry (`mauve_note` field) -- not a number to report as a final
result. Once quality clearly improves, run the already-proven N=1000 path
manually:

```bash
source setup_env.sh
python scripts/eval/generate_samples_blockflow.py \
  --checkpoint-path <snapshot.pt> \
  --output-path <out>/samples_n1000.json \
  --num-samples 1000 --device cuda:0
python scripts/eval/robust_mauve_bootstrap.py \
  --input "label=<out>/samples_n1000.json" \
  --output-dir <out>/mauve_results \
  --dataset-path /scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_test_bs128_unwrapped.dat \
  --reference-subsets-json /scratch/khiem.tran@ad.wsu.edu/blockflow_mauve_eval/reference_subsets.json \
  --device-id 0
```
(Measured generation throughput: ~3.7s/sample at commit_size=16,
num_flow_steps=16, max_new_tokens=127, all_remaining flow_scope -- N=1000
takes roughly an hour.)

### The checkpoint-eviction race, and how the watcher handles it

Composer keeps only 1 checkpoint at a time
(`composer.trainer.save_num_checkpoints_to_keep=1`): each new save (every
4,000 steps, ~55-60 minutes at this run's measured throughput) deletes the
previous file. `periodic_real_checkpoint_eval.py` polls the live checkpoint
directory and, the instant it sees a new 12k-multiple checkpoint, copies it
to a stable snapshot path *before* starting the several-minutes-long
generation/eval pass -- minimizing the race window. If a target batch's
checkpoint file is somehow already gone by the time the watcher looks (e.g.
watcher was down during that window), it records
`"status": "skipped_missing_checkpoint_file"` in the manifest rather than
silently fabricating a result.

### Manifest format

Results accumulate in a JSON manifest (one entry per evaluated batch,
`"eval_type": "real_checkpoint_eval"`), with `status` one of `complete`,
`failed_generation`, `failed_exception`, or `skipped_missing_checkpoint_file`
-- never silently omitted. A `complete` entry includes: `batch`,
`gen_ppl` (full dict from `compute_gen_ppl.py`), `entropy` (mean +
full per-position list), `mauve` (mean/std/per-subset breakdown), and
wall-clock timings for each stage.

## Real first data point (batch 20,000, ad-hoc -- not a clean 12k-multiple)

Batch 20,000 was already captured as a stable snapshot before this periodic
scheme's exact cadence (12k, 24k, 36k, ...) was finalized, so it's reported
here separately from the automated manifest (which starts at the next real
multiple, 24,000), clearly labeled as such. All numbers below are real,
measured, from the actual commands this document describes -- none invented.

- **Checkpoint**: `ep0-ba20000-rank0.pt`, snapshotted to
  `/scratch/khiem.tran@ad.wsu.edu/blockflow_mauve_eval/snapshot_ba20000.pt`.
- **Generation**: N=100, `flow_scope=all_remaining`, `commit_size=16`,
  `num_flow_steps=16`, `max_new_tokens=127`, `base_seed=1234`, unconditional
  (BOS-seeded). 100/100 samples generated, zero missing/unexpected
  checkpoint state-dict keys. Wall-clock: 367.0s (3.67s/sample, matching the
  earlier 10-sample timing test's 3.735s/sample).
- **gen_ppl** (`gpt2-large`, teacher-forced): **8,169.25** (mean NLL
  9.008), all 100 samples scored, 0 skipped.
- **Entropy at commit**: **8.526 nats** mean, over 12,119 committed
  positions across the 100 samples (for reference, max possible entropy at
  this run's `vocab_size=30522` is `ln(30522) ≈ 10.33` -- i.e. the model is
  still fairly close to uniform/uncertain at the moment it commits tokens,
  consistent with the gibberish quality observed by manual inspection).
- **MAUVE** (N=100, explicitly a cheap diagnostic -- see above): **0.00503
  ± 0.00070** (mean ± std across 5 bootstrap subsets: 0.00594, 0.00544,
  0.00483, 0.00486, 0.00407). MAUVE's own internal warning during this run
  ("clustering 200 points to 10 centroids: please provide at least 390
  training points") is a live confirmation of exactly the N=100-is-unreliable
  caveat documented above -- not a bug, an expected consequence of the
  deliberately small N.

**Honest reading**: all three metrics agree with each other and with the
manual qualitative inspection from earlier in this session (word-salad,
grammatically incoherent output) -- this checkpoint, 16.7% through training,
produces generations very far from human-like text. This is expected at
this stage, not a sign anything is broken. The real signal will be the
trend across 24k, 36k, ..., 120k as the automated watcher accumulates more
points.
