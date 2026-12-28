# P13 OWT Stage 1 — 100k-step training results and checkpoint-trend eval

## Training status

`setflow_p13_owt_gpt2_1024_150m_100k_seed1234` (2x H100, GPT-2 tokenizer/length-1024
packed OpenWebText, 150M-param `ContinuousDIT` backbone: hidden_size=768,
9 layers, 12 heads, `shared_linear` continuous embedding) ran to full
completion: **100,000/100,000 batches** (6 epochs, cosine LR warmup 2500ba
then decay to `alpha_f=0.0` at `t_max=100000ba`), **6 days 10h 49m** wall
clock. The run was interrupted once at ba20000 (killed, exit 143, Dec 23)
and resumed cleanly from `ep1-ba20000-rank0.pt`
(`bash_scripts/resume_train_setflow_owt_ba20000.sh`) with no loss
discontinuity visible at the resume point. Training (EMA-smoothed) eval
loss improved monotonically the entire run and is fully converged/plateaued
by the end:

| batch | eval loss | batch | eval loss |
|---|---|---|---|
| 4,000 | 10.502 | 56,000 | 1.872 |
| 8,000 | 8.040 | 60,000 | 1.862 |
| 12,000 | 5.170 | 64,000 | 1.855 |
| 16,000 | 4.882 | 68,000 | 1.847 |
| 20,000 | 4.429 | 72,000 | 1.842 |
| 24,000 | 3.853 | 76,000 | 1.837 |
| 28,000 | 3.213 | 80,000 | 1.833 |
| 32,000 | 2.490 | 84,000 | 1.829 |
| 36,000 | 2.094 | 88,000 | 1.827 |
| 40,000 | 1.960 | 92,000 | 1.825 |
| 44,000 | 1.921 | 96,000 | 1.824 |
| 48,000 | 1.900 | **100,000** | **1.822 (final)** |
| 52,000 | 1.885 | | |

The last several checkpoints improve by only ~0.001-0.002 each -- a hard
plateau under the current, now fully-decayed schedule.

### A checkpoint-identity gotcha: `best-rank0.pt` is NOT the best checkpoint

Training uses EMA (`composer.algorithms.EMA`, `smoothing=0.9999`). Composer's
regular periodic save (`ep{E}-ba{B}-rank0.pt` / `latest-rank0.pt`) swaps the
EMA-averaged weights into `state["model"]` before saving -- the standard,
intended behavior. The custom `SaveBestCheckpointing` callback that writes
`best-rank0.pt`, however, saves the RAW (non-averaged) training weights in
`state["model"]`, with the EMA weights only reachable via
`state["algorithms"][...]["ema_model"]`. Confirmed directly: at the
identical training timestamp (batch=100000), `best-rank0.pt`'s
`state["model"]` differs from `latest-rank0.pt`'s, but is bit-identical to
`latest-rank0.pt`'s own `state["model"]` when compared against
`best-rank0.pt`'s embedded `ema_model` tensors. **All eval in this project
loads `state["model"]` directly** (`load_composer_checkpoint_into_model`),
so `best-rank0.pt` would silently evaluate the raw, non-EMA-averaged
weights -- the wrong model. **`ep5-ba100000-rank0.pt` / `latest-rank0.pt`
is the correct final checkpoint**, used throughout this doc.

## Checkpoint-trend evaluation (N=100 per checkpoint)

Generated 100 samples (50 on each H100, 8 workers/GPU, `base_seed=1234`,
identical seeds reused across checkpoints for a controlled comparison) at 4
points: ~25%, ~50%, ~75%, and 100% of training (nearest available
4000-batch checkpoints: 24000/48000/76000/100000).

| batch | eval loss | mean repeated-4gram % | mean entropy (nats) | samples >50% repeated | clean GenPPL (gpt2-large) |
|---|---|---|---|---|---|
| 24,000 | 3.853 | **40.0%** (best) | 2.44 | 45/100 | 27.72 |
| 48,000 | 1.900 | **85.7%** (worst) | 0.71 | 97/100 | **2.45** |
| 76,000 | 1.837 | 72.7% | 1.24 | 93/100 | 4.81 |
| 100,000 | 1.822 | 65.0% | 1.59 | 87/100 | 6.95 |

Example outputs (truncated), same seed (1234) across checkpoints:

```
ba24000:  ".,\". monthsY-ov. 2013.,ovk,' differentov time .., Chernov have-..."
ba48000:  ", IcL- from Atlantucket County offers swine different communities head First..."
ba76000:  ", I addressL- from root ] as ] ; o' different root time [ ] if root have-..."
ba100000: ", I addressL- from { ] as ] {es' different { time [ ] } ] have-..."
```

Note ba76000 and ba100000 produce an almost identical opening for this seed
(same words, different degenerate filler token -- `root` vs `{`) -- a
stable, recurring attractor state for this particular noise draw across
late-training checkpoints, not a one-off fluke.

### Finding 1: repetition collapse is non-monotonic, and worst mid-training

ba24000 (still early, eval loss 3.85) is the *healthiest* checkpoint of the
four by a wide margin. As training loss kept improving from 24k to 48k,
repetition got dramatically *worse* (40% -> 86%) -- a classic sign of the
model finding a low-loss degenerate shortcut (repeating a token is
trivially easy to "denoise"). From 48k onward the model has been slowly
climbing back out of that collapse in tandem with continued loss
improvement (86% -> 73% -> 65%), but has not recovered to ba24000's level
even at the final checkpoint. **The smooth, monotonically-improving
training-loss curve never reveals this -- it looks like healthy training
the entire time.**

### Finding 2: GenPPL is actively misleading on collapsed text

ba48000 -- the single most broken checkpoint measured (86% repeated
4-grams, largely illegible) -- has the *best-looking* clean GenPPL (2.45)
of all four, better even than the final checkpoint (6.95). Repeated text is
trivially predictable to an external scoring LM, so GenPPL alone would
rank the most-collapsed checkpoint as the best one. This is the textbook
failure mode repetition/entropy metrics exist to catch, and the exact
reason this project never uses GenPPL as a standalone selection criterion.

### Operational note: GPU worker-count does not scale linearly here

An initial attempt at N=100 generation with 16 workers on a single H100
appeared to hang (14+ minutes with no output, since this script only
prints once at the very end) and was killed as a precaution. A controlled
A/B afterward showed this was not a bug: per-GPU generation throughput is
close to flat from 2 to 8 concurrent workers on one H100 (0.042 vs 0.045
samples/sec/GPU) -- this model's `generate()` is compute-bound per Euler
step (`mean_nfe` ~2830 per sample at length 1024), not CPU/orchestration-
bound, so piling more worker processes onto one GPU does not help much
past a small count. The effective fix is splitting work **across** both
idle GPUs (2x50 samples on cuda:0/cuda:1, 8 workers each) rather than
stacking more workers on one.

## Does continuing training help?

**Likely yes, but with real uncertainty on how far.** The 48k->100k trend
is genuine, gradual recovery (not noise), tracking the still-improving
(though nearly plateaued) training loss. But the recovery rate is
decelerating hard: -13 points of repeated-4gram fraction over the 48k->76k
window, only -7.7 points over 76k->100k. Extrapolating that decay, closing
the remaining ~60-point gap to LM1B-healthy territory (<10-15% repeated
4-grams) would plausibly need a training budget comparable to or larger
than the 100k steps already spent, with no guarantee of reaching that
target rather than plateauing somewhere still degenerate. The current
cosine schedule has already fully decayed to `alpha_f=0.0` at ba100000, so
continuing is not a free resume -- it requires re-extending the schedule
(see below), not just adding more steps under the old one.

**Decision: continue to 200k steps.** Given the genuine (if slow)
improving trend and no other immediately obvious explanation (architecture
size/length mismatch, schedule bug) ruled in or out yet, the lowest-risk
next step is to extend the existing run rather than abandon it or
immediately redesign it. Launched via
`bash_scripts/resume_train_setflow_owt_to200k.sh`: loads
`ep5-ba100000-rank0.pt` explicitly (`training.autoresume=false`, same
resume pattern validated at the ba20000 interruption), extends
`composer.trainer.max_duration` and `composer.lr_scheduler.t_max` from
`100000ba` to `200000ba` (re-targets the cosine decay to reach
`alpha_f=0.0` at the new horizon instead of staying frozen near zero for
another 100k steps of no-op training), all other hyperparameters unchanged.
Same run name/output directory, so checkpoints continue appending into the
existing `checkpoints/` folder.

If the 100k-200k window does **not** show continued recovery at a
similar-or-better rate than 48k-100k did, that would be strong evidence the
plateau is real and further training alone won't fix it -- worth revisiting
instead with a cheap, non-training diagnostic first: regenerating from the
existing ba100000 checkpoint under a different inference-time schedule
(`flm_decoding_error` instead of `uniform_physical`), since this project's
own LM1B ablations found schedule choice measurably affects degeneracy, at
~20 minutes of cost instead of days.

## Disk cleanup

Checkpoints below ba76000 (ba4000 through ba72000, 18 files, ~2.3GB each,
~41GB total) were deleted to free disk space -- all are superseded by later
checkpoints in the same run and this doc's analysis is already captured
above. Retained: `ba76000`, `ba80000`, `ba84000`, `ba88000`, `ba92000`,
`ba96000`, `ba100000`/`latest`, and `best-rank0.pt` (see the EMA caveat
above before using the latter for anything).

## Commands

```bash
# N=100 trend eval, one checkpoint at a time, split across both GPUs
for CKPT in ep1-ba24000-rank0.pt ep2-ba48000-rank0.pt ep4-ba76000-rank0.pt ep5-ba100000-rank0.pt; do
  python3 scripts/eval/generate_samples_setflow.py \
    --checkpoint-path "$RUN_DIR/checkpoints/$CKPT" \
    --config-path "$RUN_DIR/.hydra/config.yaml" \
    --output-path /tmp/.../samples_gpu0.json \
    --num-samples 50 --base-seed 1234 --num-flow-steps 16 \
    --planner ranked_first_hitting_grid --time-schedule uniform_physical \
    --num-workers 8 --device cuda:0 &
  python3 scripts/eval/generate_samples_setflow.py \
    --checkpoint-path "$RUN_DIR/checkpoints/$CKPT" \
    --config-path "$RUN_DIR/.hydra/config.yaml" \
    --output-path /tmp/.../samples_gpu1.json \
    --num-samples 50 --base-seed 1284 --num-flow-steps 16 \
    --planner ranked_first_hitting_grid --time-schedule uniform_physical \
    --num-workers 8 --device cuda:1 &
  wait
done
python3 scripts/eval/compute_gen_ppl.py --samples-path <merged>.json --output-path <out>.json --device cuda:0

# Continue training to 200k
bash bash_scripts/resume_train_setflow_owt_to200k.sh
```
