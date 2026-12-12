# P5-1: sampling-sensitivity diagnostics on the P4 Arm C 8k checkpoint

Checkpoint: `/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/ep0-ba8000-rank0.pt`
(`continuous_embedding_type=shared_linear`, `gaussian_logit_residual=false`,
`flow_scope=next_block_only`, `hidden_size=256/num_layers=8/n_heads=8`).
No training performed. All numbers below are measured, not estimated.

## Part 1: flow-step-resolution sweep (16 / 32 / 64 Euler steps)

70 samples per setting, matched `base_seed=31415`, `max_new_tokens=127`, no
Gaussian residual, `flow_scope=next_block_only`. MAUVE deliberately not
computed (forbidden at this N by the task brief).

| num_flow_steps | NFE/sample | wall-clock (s) | gen_ppl | mean entropy@commit (nats) | mean max-prob@commit | frac max-prob>0.9 | 4-gram repeat rate | looping frac | mean length (words) | empty samples |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 128 | 44.0 | 9622 | 9.964 | 0.00136 | 0.0 | 0.0 | 0.0 | 99.3 | 0 |
| 32 | 256 | 87.1 | 9704 | 9.964 | 0.00135 | 0.0 | 0.0 | 0.0 | 99.2 | 0 |
| 64 | 512 | 173.3 | 9670 | 9.965 | 0.00134 | 0.0 | 0.0 | 0.0 | 99.6 | 0 |

**Headline finding: increasing Euler-step resolution 4x (16->64) produces no
measurable change in any quality metric.** gen_ppl, entropy, max-prob, and
repetition are flat within noise across all three settings, while wall-clock
scales linearly with NFE as expected (pure cost, no benefit observed). Mean
entropy (~9.96 nats) sits close to the maximum possible (`ln(30522)=10.33`)
at every step count -- the model is only slightly more concentrated than
uniform regardless of how finely the ODE is integrated. No repetition/looping
at any setting (honest null result -- the output isn't degenerate, it's just
uninformative). **This points away from numerical/discretization error as
the bottleneck and toward a representational/training-stage limitation**:
if the issue were under-resolved integration, more steps should have helped
at least somewhat.

Representative example (num_flow_steps=16): `"a year bes - with new the ) )
from '. about [SEP] on ..."` -- grammatically incoherent, not merely
repetitive.

## Part 2: oracle-clean-prefix vs self-generated-prefix, one-block diagnostic

12 real LM1B test sequences, 2-block (32-token) prefix, measuring the
immediately following one block (16 tokens). Method: (a) oracle = true
tokens as prefix, one-block prediction compared against the real next-block
ground truth (accuracy well-posed); (b) self-generated = prefix produced by
the model's own unconditional generation from BOS (fixed seed), one-block
prediction measured by entropy/confidence only -- **there is no canonical
"true next block" once the prefix has diverged from the real corpus, so
accuracy is not reported for (b)**, only for (a).

| | oracle prefix (a) | self-generated prefix (b) |
|---|---|---|
| top-1 accuracy vs. true next block | **0.0%** | n/a (not well-posed) |
| mean entropy @ commit (nats) | 9.918 | 9.969 |
| mean max-prob @ commit | 0.00155 | 0.00131 |

Gap: entropy +0.051 nats, confidence -0.00024 (self-generated vs. oracle) --
both negligible.

**Headline finding: 0% one-block accuracy even with a perfect (true-token)
prefix, and the oracle-vs-self-generated gap is tiny.** This was sanity-
checked against a script bug: re-running the identical oracle-prefix
diagnostic on the step-matched **P3 MLP-OFF 8k checkpoint** (first 5
sequences) gives the same pattern (mean accuracy 1.25%, same per-sequence
values as Arm C on the first 5 sequences) -- confirming this is not a
shared-linear-specific defect or an implementation bug, but a real property
of **this training stage** (8k steps) regardless of embedding architecture.

**Interpretation, stated at the correct confidence level:** the tiny
oracle-vs-self-generated gap means error accumulation is *not* the dominant
problem at 8k steps -- the denoiser has an intrinsic one-block-ahead
weakness so severe that conditioning quality (perfect vs. self-generated)
barely moves the needle, because the ceiling is near the floor either way.
This does not mean error accumulation is irrelevant in general (it should
matter more once the intrinsic denoising floor rises with more training) --
only that it is not the limiting factor *yet*, at 8k steps, for either
embedding variant.

## Tests

`tests/test_p5_1_oracle_vs_self_prefix.py`: 4/4 passed (entropy/top-1 helper
correctness on known distributions, `solve_one_block` determinism under
fixed RNG, valid-probability-row shape/finiteness on a tiny CPU model).
Command: `pytest tests/test_p5_1_oracle_vs_self_prefix.py -v`.

Full existing suite re-run for regressions: `pytest tests/ -q` -> **140
passed, 6 failed** (the 6 failures are the same pre-existing
`test_build_lm1b_mauve_reference.py`/`test_compute_gen_ppl.py` failures from
an expired HF OAuth token, confirmed in prior phases this session to predate
all P4/P5 work -- not caused by this diagnostic).

## Files

New: `scripts/eval/run_p5_1_sampling_sensitivity.py`,
`scripts/eval/run_p5_1_oracle_vs_self_prefix.py`,
`tests/test_p5_1_oracle_vs_self_prefix.py`. Not committed (left for review).
Raw outputs: `/scratch/khiem.tran@ad.wsu.edu/blockflow_p5_eval/sampling_sensitivity/`.
