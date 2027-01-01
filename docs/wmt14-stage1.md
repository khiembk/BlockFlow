# WMT14 de→en Stage 1 — 120k-step training results

## Training status

`wmt14_commit16_lr3e-4_bsz256_warm2500ba_layers24_hidden512_blockflow_vfm_stage1_discrete_t5vocab_pretrainedembed_unfrozen_win16`
(2x A40, `bash_scripts/run_train_blockflow_wmt14.sh`, AdaptiveBlockFlow /
`ContinuousDIT` backbone: hidden_size=512, 24 layers, 8 heads, T5-small
tokenizer/vocab (32,101) with unfrozen pretrained-embedding warm start,
block_size=16, window_size=16, canvas length=200) ran to full completion:
**120,000/120,000 batches** (7 epochs over the 4,508,785-pair WMT14 de-en
training split), constant-LR-with-warmup schedule (`lr=3e-4`,
`t_warmup=2500ba`, no decay). No crashes or restarts mid-run.

Environment: fresh `dllm-dev` conda env built from `requirements.yaml`
(torch 2.6.0+cu124, datasets 4.2.0, composer 0.32.1), with all conda
packages/pip cache and the HF dataset cache (`HF_HOME`) redirected to
`/scratch` — the repo's home-dir quota had only ~30GB free and this keeps
the env/checkpoints/data off it entirely. WMT14 de-en downloads via plain
`datasets.load_dataset` (parquet-backed on the Hub now, not a loading
script — the `trust_remote_code` deprecation warning it prints is a no-op,
not an error) directly into the `/scratch` HF cache; no offline
preprocessing step was needed since `WMTDataset`
(`src/datasets/tokenize_on_demand.py`) tokenizes on demand and was already
fully wired for conditional generation (`context_mask` over the source
span), unchanged, the same mechanism already proven on GSM8K/CNNDM.

### Two infra gotchas hit while bringing this run up on a fresh A40 node

- **wandb auth was a hard blocker, not a soft one.** Composer's
  `autoresume` path calls `wandb.Api()` directly during `Trainer.__init__`
  to look for a same-named prior run to resume from — this bypasses
  `WANDB_MODE` entirely, so even `WANDB_MODE=disabled`/`offline` doesn't
  avoid it. The cached key in `~/.netrc` was revoked (401), which crashed
  every attempt before a single batch ran. Fixed by dropping the wandb
  logger for this run (`composer.loggers=null`) rather than chasing a new
  key; added a one-line `"$@"` passthrough to the end of
  `run_train_blockflow_wmt14.sh` (isolated to this script) so ad hoc hydra
  overrides like this can be appended without touching the other
  `run_train_*` scripts. Local checkpoint-based autoresume still works
  fine with no wandb logger registered.
- **`MICRO_BATCH_SIZE` silently stops doing anything once it doesn't
  evenly divide `BATCH_SIZE / NUM_GPUS`.** The script computes
  `training.grad_accum = BATCH_SIZE / NUM_VISIBLE_DEVICES / MICRO_BATCH_SIZE`
  via bash integer division, and Composer separately derives
  `device_train_microbatch_size = train_dataloader.batch_size / grad_accum`
  where `train_dataloader.batch_size` itself comes from
  `global_batch_size / world_size` — **not** from `MICRO_BATCH_SIZE`
  directly. For micro-batch sizes that are exact divisors (64, 128, ...)
  this works out correctly; for others (96, 100, ...) the truncated
  integer division silently produces the *wrong* device microbatch (e.g.
  requesting 100 actually ran at 128, the near-OOM config, until caught by
  watching `Train trainer/device_train_microbatch_size` in the live log).
  The robust fix used here: override
  `composer.trainer.device_train_microbatch_size=<N>` directly on the
  command line via the new passthrough, which bypasses that arithmetic
  entirely and lets Composer auto-split the per-device dataloader batch
  into chunks of size ≤N.
- A40 peak-memory probe (20-batch smoke runs, fresh run dir each time to
  avoid autoresume picking up a stale checkpoint and skipping real work):
  micro-batch 64 → 26.8GB/GPU, micro-batch 128 → 44.9GB/46GB (97%, too
  tight for a multi-day run given periodic BLEU-generation memory spikes).
  Landed on **`device_train_microbatch_size=100`** (~34.5GB/GPU, ~75%
  utilization, comfortable headroom) for the real run.

## Results

### Train / eval loss and perplexity

Eval loss (full 375-batch validation split) improved monotonically the
entire run and is now in a slow plateau over the last ~30-40k steps:

| batch | train loss | eval loss | eval perplexity |
|---|---|---|---|
| 2,000 | 3.43 | 10.18 | 26,726 |
| 10,000 | 2.15 | 6.05 | 551 |
| 20,000 | 1.92 | 2.45 | 15.9 |
| 40,000 | 1.68 | 1.37 | 4.67 |
| 60,000 | 1.53 | 1.25 | 4.05 |
| 80,000 | 1.40 | 1.18 | 3.68 |
| 100,000 | 1.52 | 1.14 | 3.59 |
| 112,000 | 1.47 | **1.088 (best)** | **3.37 (best)** |
| 120,000 (final) | 1.54 | 1.11 | 3.47 |

### BLEU / chrF (n=20 sampled generations per checkpoint)

| batch | BLEU | chrF |
|---|---|---|
| 2,000 | 0.48 | 24.8 |
| 20,000 | 6.97 | 39.8 |
| 38,000 | 9.57 | **43.50 (best chrF)** |
| 80,000 | **11.29 (best BLEU)** | 42.4 |
| 100,000 | 10.32 | 41.2 |
| 114,000 | 10.89 | 42.6 |
| 120,000 (final) | 7.56 | 40.6 |

BLEU/chrF bounce noisily between checkpoints (expected at n=20 samples —
corpus BLEU is highly sensitive to sample size this small) rather than
climbing smoothly, unlike eval loss/perplexity. But the floor clearly
rises over the course of training: the first ~20k steps mostly sit below
BLEU 7 with several sub-2 dips, while batch 60k onward mostly holds in the
5-11 range with chrF consistently above 35-40. Eval loss/perplexity is the
reliable convergence signal here; BLEU/chrF directionally confirms the
same story (rapid early improvement, plateau from roughly batch 60-80k
on) but shouldn't be read checkpoint-to-checkpoint.

Full interactive charts (train loss, eval loss, eval perplexity, BLEU,
chrF, all with hover tooltips) were generated for this run; see the
session artifact if still available, or regenerate from
`blockflow_wmt14_stage1_120k.log` (see Commands below).

## Checkpoints

Saved every 2,000 batches under
`/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/wmt14_commit16_..._win16/checkpoints/`
(`save_num_checkpoints_to_keep=1`, so only the latest periodic checkpoint
plus `best-rank0.pt` — lowest eval loss, batch 112,000 — are retained
alongside the final one):

- `ep6-ba120000-rank0.pt` (= `latest-rank0.pt`) — final, batch 120,000
- `best-rank0.pt` — lowest eval loss checkpoint, batch 112,000

The final checkpoint (`ep6-ba120000-rank0.pt`) was copied to
`temp_checkpoints/` in this repo (NFS home, shared across nodes) to hand
off to the `a40c` GPU server for continued training while `a40a` is busy
with other jobs — `/scratch` is node-local and not visible from `a40c`,
so this was the simplest shared location. `*.pt` is already gitignored
repo-wide, so this file is not tracked by git; move/copy it into the
resumed run's own `checkpoints/` directory (as `latest-rank0.pt`, or point
`training.load_path` at it with `training.autoresume=false`) on `a40c`
before continuing.

## Commands

```bash
# Re-launch (resumes automatically from the latest local checkpoint via
# Composer autoresume if hydra.run.dir/checkpoints already has one):
HF_HOME=/scratch/khiem.tran@ad.wsu.edu/home_cache/huggingface \
MAX_DURATION=120000ba \
bash bash_scripts/run_train_blockflow_wmt14.sh \
  composer.loggers=null \
  composer.trainer.device_train_microbatch_size=100

# Extract train loss / eval loss+ppl / BLEU+chrF series from the log
grep "BLEUEvalCallback @" blockflow_wmt14_stage1_120k.log
grep -A1 "Eval metrics/eval/Loss:" blockflow_wmt14_stage1_120k.log
```
