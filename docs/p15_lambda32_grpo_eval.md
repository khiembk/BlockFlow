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

### N=1000 confirmation (steps 1400 and 1500) -- a critical correction

| step | clean GenPPL | FLM GenPPL | filtered entropy | rep-4gram | MAUVE mean (sample SD) |
|---|---|---|---|---|---|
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

**Current recommendation: `policy_step1400.pt`, not the nominally-final
`policy_step1500.pt`**, based on the N=1000 evaluation. (Checkpoints 1200
and 1300 are being evaluated at N=1000 as a follow-up to fill in the
trend between 800 and 1400 at the same robust scale -- see below.)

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
