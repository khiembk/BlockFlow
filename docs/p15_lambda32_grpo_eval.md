# P15 — Stage 2 GRPO, Transformer + position-bias init, lambda_h=32 entropy-floor reward

## Run config

`grpo_lm1b_p14j_transformer_posbias015` (`outputs/p15/transformer_posbias015_lh32` via
`outputs/p14j/transformer_posbias015_lh32`): Transformer-architecture adaptive
mask policy, initialized from the P14i position-bias checkpoint
(`position_bias_init_alpha=0.15`), trained with the P14i-D entropy-floor
reward (`h_floor=0.85`, `lambda_h=32.0`) against the frozen P11 150M LM1B
generator (`setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt`, W=16, H=85).
**1500 optimizer updates, 750 two-pass PPO groups, completed cleanly**
(`"P14g two-pass training complete: 750 successful groups (target 750), 1500
optimizer steps (target 1500)"`), `trainable_params=398993`. Checkpoints saved
every 50 steps, validation sweeps every 100 steps.

Training diagnostics throughout were stable: `mean_reward` in a narrow band
(-5.15 to -5.42), `mean_normalized_entropy_h` consistently 0.86-0.89 (well
clear of the 0.85 floor), `fraction_below_h_floor` fluctuating 0-17.5% (the
entropy penalty actively regulating, never runaway), `mean_rep4` near-zero
throughout (no repetition collapse at any point) -- unlike the concurrent
P13 OWT run, this training never showed signs of reward hacking or
degenerate collapse.

## Checkpoint-trend evaluation methodology

Evaluated checkpoints at steps 200, 700, 800 (N=100, early screening) and
1400, 1500/final (N=100 screening, then N=1000 for a robust final
comparison). Generation via `scripts/eval/generate_samples_setflow_budget.py
--method local_adaptive` against the same frozen LM1B generator; scoring via
`compute_gen_ppl.py` (clean), `compute_gen_ppl_flm.py` (FLM-compatible),
`p14i_aggregate_diversity.py` (entropy/rep-4gram), `robust_mauve_bootstrap.py`
(MAUVE, `--reference-seed 42 --mauve-seed 1`).

### N=100 trend (steps 200/700/800/1400/1500)

| step | clean GenPPL | FLM GenPPL | filtered entropy | rep-4gram | MAUVE mean (sample SD) |
|---|---|---|---|---|---|
| 200 | 161.22 | 111.88 | 4.259 | 0.073% | 0.921 (0.081) |
| 700 | 150.74 | 104.86 | 4.236 | 0.056% | 0.939 (0.063) |
| 800 | 147.68 | 99.92 | 4.242 | 0.048% | 0.909 (0.043) |
| 1400 | 124.59 | 82.10 | 4.145 | 0.11% | 0.823 (0.118) |
| 1500 (final) | 127.53 | 87.56 | 4.158 | 0.14% | **0.971** (0.017) |

GenPPL improved monotonically and substantially across training (FLM:
111.88 -> 87.56). Entropy stayed healthy throughout (never dropped below
~4.1 nats, nowhere near the OWT run's collapse into 0.7-1.6 nats).
Repetition stayed negligible (<0.15%) at every checkpoint. At N=100, step1500
looked like the clear best checkpoint (MAUVE 0.971, tightest spread of the
whole run).

### N=1000 confirmation (steps 1200, 1300, 1400, 1500) -- a critical correction

| step | clean GenPPL | FLM GenPPL | filtered entropy | rep-4gram | MAUVE mean (sample SD) |
|---|---|---|---|---|---|
| 1200 | 130.85 | 87.42 | 4.172 | 0.12% | 0.647 (0.034) |
| 1300 | 119.74 | 80.90 | 4.156 | 0.17% | 0.742 (0.052) |
| 1400 | **117.69** | **77.91** | 4.148 | 0.21% | **0.749** (0.018) |
| 1500 (final) | 125.06 | 84.83 | 4.160 | **0.12%** | 0.708 (0.034) |

**The N=100 MAUVE ranking reverses at N=1000.** step1500 looked dramatically
better at N=100 (0.971 vs 0.823), but at the robust N=1000 scale step1400 is
actually better on MAUVE (0.749 vs 0.708) *and* on both GenPPL variants,
while step1500 only keeps a small, likely-negligible edge on repetition
(0.12% vs 0.21%, both far below any concerning threshold). The N=1000 sample
SDs (0.018, 0.034) are far tighter than the N=100 ones (0.118, 0.017 --
note even step1500's own N=100 "tight" SD of 0.017 did not predict its
N=1000 value correctly), confirming N=100 MAUVE comparisons between
checkpoints this close are not reliable for ranking and N=1000 should be
treated as the trustworthy number whenever the two disagree.

Filling in the 1200/1300 trend (closing the gap between step800 and
step1400) shows both GenPPL variants and MAUVE improving in the second half
of training, with step1400 the peak and step1500 a slight regression on
GenPPL/MAUVE (step1500's only edge is a marginally lower rep-4gram, not
decisive). step1200's lower MAUVE (0.647) relative to 1300/1400 is
consistent with it being the least-trained of the four, not noise -- its
sample SD (0.034) is in the same tight range as the other N=1000 runs.

**Current recommendation: `policy_step1400.pt`, not the nominally-final
`policy_step1500.pt`**, based on the full N=1000 trend above.

## Generation infrastructure notes (N=1000 scale)

`generate_samples_setflow_budget.py` has no `--num-workers` flag -- it
generates one sample at a time, sequentially, inside a single process. For
N=1000 we shard the work ourselves across multiple concurrent CLI
invocations with disjoint `--base-seed` ranges.

**First attempt (8 workers/checkpoint = 16 total) stalled for 5+ hours with
zero output.** Root cause, confirmed directly (not assumed): `uptime` showed
`load average: 430+` against only 48 cores on the shared node -- other
users' jobs, not ours or the one GPU-sharing tenant, had saturated the CPU
scheduler node-wide. `py-spy dump` on a live worker confirmed it was
genuinely executing the model forward pass (not deadlocked), just starved
of CPU time slices. The published 8-workers/GPU benchmark for this exact
script (see `docs/p14h_phase1_lm1b_eval.md`) was measured on an uncontended
node and does not hold under this kind of external load -- more concurrent
processes under severe oversubscription adds pure overhead (context
switching, redundant per-process model/CUDA-context loading) with no
corresponding throughput gain.

**Fix:** (1) reduced to 2 workers/checkpoint (4 total), and (2) switched
from "one shot, write only at the very end" to looping each worker through
small sequential batches (20 samples/CLI-call), writing each batch to its
own file immediately -- gives real incremental progress visibility (we were
previously flying blind for hours with no way to distinguish "slow" from
"stuck") and natural resumability if interrupted. Once node load eased back
to a normal ~3-130 range, both checkpoints' full N=1000 runs completed in a
few hours with zero errors.

**`--device cuda:1` bug in `generate_samples_setflow_budget.py`.**
`run_local_adaptive_record` (line ~318) derives the rollout device via
`next(model.parameters()).device.type`, which returns the bare string
`"cuda"` (index stripped), not `"cuda:1"`. Tensors built from that string
silently land on the process's default CUDA device (index 0) while the
model's own weights stay on whatever device `--device` actually loaded them
onto -- a device mismatch that only manifests when targeting a non-zero GPU
index directly (`--device cuda:0` is unaffected, since index 0 is also the
default). Symptom: `RuntimeError: indices should be either on cpu or on the
same device as the indexed tensor (cuda:1)` inside
`EmbeddingLayer.forward`/`vocab_embed`. **Workaround** (used for all
`cuda:1`-targeted workers below): set `CUDA_VISIBLE_DEVICES=1` and pass
`--device cuda:0` -- within the restricted-visibility process, `cuda:0` now
refers to the physical second GPU, and the bare `"cuda"` string resolves
correctly since it's the only visible device. The bug itself is unfixed in
`generate_samples_setflow_budget.py`.

## P15-B follow-up (in progress, not final)

Two continuations resumed from the verified `policy_step1400.pt` (sha256
`9e6e4f432a136784c5512df236919346c4c6b640796e8ae4db11be51ae29eecc`), each
extending to 2400 total optimizer steps (1200 groups) with everything else
unchanged except the entropy-floor hinge: `hf085` keeps `h_floor=0.85`
(control, continuing the production setting) and `hf086` raises it to
`0.86`. Both confirmed resuming correctly (restored `group_count=700`,
`optimizer_step_count=1400`, schedule extended from 750 to 1200 groups) and
resolving their own run's `reward.h_floor` fresh on every restart (verified
synthetically: identical NLL/repetition, `h=0.855` -> raising the floor from
0.85 to 0.86 reduces reward by exactly 0.16 at `lambda_h=32`, matching
`-lambda_h * (0.86 - 0.855)`).

`hf086` (h_floor=0.86) completed cleanly at step2400. `hf085` (h_floor=0.85,
sharing GPU0 with an external tenant job, hence slower) is still running as
of this entry.

N=1000 eval of `hf086`'s final checkpoint (`policy_step2400.pt`, same seeds
1234-2233, same 5 reference subsets as above):

| step | clean GenPPL | FLM GenPPL | filtered entropy | rep-4gram | MAUVE mean (sample SD) |
|---|---|---|---|---|---|
| hf086 step2400 (h_floor=0.86) | 119.12 | 79.49 | 4.145 | 0.17% | 0.681 (0.044) |

hf086 step2400 beats step1300 and step1500 on both GenPPL variants and is a
close second to step1400 (the current best), with healthy entropy/rep4 --
no collapse or reward hacking from the higher floor. On MAUVE, though, it
trails both step1300 (0.742) and step1400 (0.749), so the higher floor has
not yet produced a checkpoint that beats the established best outright.
**This is not the real control comparison** -- `hf085` (h_floor=0.85,
continued from the same step1400 checkpoint under the same extra 1000
steps) is the correct baseline for isolating the floor's effect, and it has
not finished. A full writeup (`docs/p15b_entropy_floor.md`) with the
matched hf085-vs-hf086 comparison, screening across intermediate
checkpoints, and a locked finalist evaluation is still pending.

## Reproduction

```bash
# N=1000, 2 workers/checkpoint, batch=20 samples/write (see /tmp/run_worker_batches.sh pattern)
GEN_CKPT=/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt
for SEED_OFFSET in 0 500; do
  python3 scripts/eval/generate_samples_setflow_budget.py \
    --checkpoint-path "$GEN_CKPT" --expected-batch 130000 \
    --method local_adaptive --policy-checkpoint <policy_stepN.pt> \
    --window 16 --budget-rounds 85 \
    --base-seed $((1234 + SEED_OFFSET)) --num-samples 20 \
    --output-path <batch_file>.json --device cuda:0 &
done
# merge all batch files' "records" (sort by seed, assert 1000 distinct) into one samples_n1000.json

python3 scripts/eval/compute_gen_ppl.py --samples-path samples_n1000.json --output-path cleanppl.json --device cuda:0
PYTHONPATH=. python3 scripts/eval/compute_gen_ppl_flm.py --samples-path samples_n1000.json --output-path flmppl.json \
  --source-tokenizer bert-base-uncased --max-length 128 --device cuda:0
python3 scripts/eval/p14i_aggregate_diversity.py --inputs step1400=samples_n1000.json --output-path diversity.json
PYTHONPATH=. python3 scripts/eval/robust_mauve_bootstrap.py \
  --input "step1400=samples_n1000.json" --output-dir mauve/ \
  --dataset-path /scratch/khiem.tran@ad.wsu.edu/blockflow_p14_data/lm1b_test_bs128_packed_setflow.dat \
  --reference-subsets-json mauve_reference_subsets_n1000.json \
  --reference-size 1000 --num-subsets 5 --reference-seed 42 --mauve-seed 1 --device-id 0
```
