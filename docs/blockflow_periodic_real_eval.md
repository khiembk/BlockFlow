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

## Accumulated real-checkpoint-eval results (updated as the run progresses)

All numbers below are real, taken directly from
`/scratch/khiem.tran@ad.wsu.edu/blockflow_mauve_eval/periodic/manifest.json`
and the training log. Never invented.

| Batch | Entropy-at-commit (nats) | gen_ppl (gpt2-large) | MAUVE (N=100, mean +/- std) | Status |
|---|---|---|---|---|
| 20,000 (ad hoc) | 8.526 | 8,169.2 | 0.00503 +/- 0.00070 | complete |
| 24,000 | 7.738 | 6,101.5 | 0.00669 +/- 0.00143 | complete |
| 36,000 | 5.373 | 2,376.4 | 0.02589 +/- 0.00622 | complete |
| 48,000 | 4.345 | 1,445.7 | 0.08858 +/- 0.03565 | complete |
| 60,000 / 72,000 / 84,000 | -- | -- | -- | **permanently lost** -- see "Bug: epoch-0-hardcoded checkpoint lookup" below |
| 96,000 | (in progress as of this writing) | | | |

**Trend (through the points we have)**: MAUVE improved roughly 18x from
20k to 48k (0.005 -> 0.089) and gen_ppl dropped roughly 5.6x (8,169 ->
1,446) over the same span -- real, consistent improvement, but still
*far* below anything resembling coherent text (a good/human-level MAUVE
score is typically in the 0.7-0.9+ range).

### Internal training eval (teacher-forced, full 306,688-row test set, every 4,000 steps)

| Batch | Eval Loss | Eval PPL |
|---|---|---|
| 24,000 | -- | 48.70 |
| 36,000 | -- | 32.67 |
| 48,000 | -- | 28.47 |
| 60,000 | 2.8344 | 26.01 |
| 72,000 | 2.7738 | 24.46 |
| 84,000 | 2.7266 | 23.24 |
| 92,000 | 2.7102 | 22.77 |
| 96,000 | 2.6988 | 22.54 |

Monotonically decreasing throughout, no overfitting/divergence signal, but
the per-4,000-step improvement has roughly halved in the back half of the
run (consistent with the `cosine_annealing_with_warmup` LR schedule
annealing toward its `t_max=120000`, `alpha_f=0.0` endpoint -- some of this
deceleration is the schedule winding down, not necessarily a hard capacity
ceiling).

## Incident: training crash and resume (batch ~24,000, 2026-12-09)

The training job reached batch 24,000 cleanly, then was killed by an
external `SIGTERM` (`received shutdown signal signal=terminated` in the
log) correlating with a Claude Code session boundary -- not a training bug,
not OOM, not a NCCL failure. The run had been launched via the harness's
background-task tracking rather than `nohup`+`disown`, which made it
vulnerable to this. Lesson applied immediately: every long-running process
launched for the rest of this session (training resume, the periodic
watcher) uses `nohup ... & disown` specifically so it survives this kind of
event.

Resuming via `composer.trainer.load_path=<ep0-ba20000-rank0.pt>` initially
*hung* -- `py-spy` showed the process genuinely progressing (different
stack frames across repeated dumps: collator padding -> HF `datasets`
tensorization -> `pin_memory`) but at a tiny fraction of normal speed.
Root cause, confirmed via `uptime`: the shared host was severely
CPU-oversubscribed (`load average` 73-87 on a 48-core machine, from other
users' concurrent jobs) -- not a code bug. Two things were tried/changed
along the way:
- `+composer.trainer.load_ignore_keys=[state/dataset_state]` to skip
  replaying the exact dataloader position on resume (model/optimizer/EMA
  state still restore correctly; only the data iteration order restarts
  fresh rather than exactly replaying the consumed portion). Kept as a
  reasonable, low-risk choice, though the system-load finding means it
  likely wasn't the actual fix for the slowness.
- Verified the LM1B training dataset itself is clean (`input_ids` length
  is exactly 128 for all 30,301,028 rows, zero outliers) before concluding
  the slowness was pure CPU contention rather than a pathological example.

Training resumed successfully from batch 20,000 once system load eased and
has been running continuously since (now past the crash point, into epoch
2 of the dataset, with eval metrics continuing the identical pre-crash
improvement trend -- no quality regression from the incident).

## Bug: epoch-0-hardcoded checkpoint lookup in the periodic watcher

`periodic_real_checkpoint_eval.py` originally looked up a target batch's
checkpoint via the literal path `checkpoint_dir / f"ep0-ba{batch}-rank0.pt"`
-- hardcoding epoch 0. Composer's checkpoint filenames embed the *epoch*
they were saved under (`ep0-ba24000-rank0.pt`, `ep1-ba96000-rank0.pt`, ...),
which increments whenever training crosses an epoch boundary (here, partway
through the second traversal of the 30.3M-row LM1B train set, around batch
~85,000-92,000). Every checkpoint saved after that rollover genuinely
existed on disk but under an `ep1-` prefix the watcher never checked --
so it logged `"status": "skipped_missing_checkpoint_file"` for 60,000,
72,000, and 84,000 even though (at least for a while) the files were real
and present.

**Fix**: `find_checkpoint_for_batch()` now matches any `ep{E}-ba{batch}-
rank0.pt` via the same `CHECKPOINT_RE` regex `find_latest_checkpoint()`
already used correctly, regardless of epoch number.

**Consequences**: 60,000/72,000/84,000 are unrecoverable -- `save_num_
checkpoints_to_keep=1` means each subsequent save deletes the prior
checkpoint file, and by the time the bug was found and fixed, all three
had already been overwritten by later saves. 96,000 was still the current
(not-yet-evicted) checkpoint at the moment the bug was found, so it was
recovered: removed its erroneous manifest entry and restarted the watcher
with the fix in place before the next save (at 100,000) could evict it.
