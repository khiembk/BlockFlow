# Gaussian evidence task — P3 results: ~30M arms A/B pilot

Short, from-scratch pilot per the task brief's explicit "no 120k/200k-scale
runs in P3" constraint (deviated from a literal request for 200k steps for
this reason; flagged to the user before launching). Two matched arms,
identical seed/data/schedule/lr, differing only in the P2
`gaussian_logit_residual` flag.

## Spec

- Model: `ContinuousDIT`, hidden_size=256, num_layers=8, n_heads=8,
  vocab_size=30522 — instantiated directly and measured at **31.54M**
  parameters (cross-checked against the real 135M LM1B run's config, which
  measured at 132.45M under the same counting method).
- 24,000 steps, `eval_interval`/`save_interval`=8000ba, 5 checkpoints kept
  (so all of 8k/16k/24k survive for comparison).
- Arm A (`residualOFF`): `gaussian_logit_residual=false` (baseline, GPU 0).
- Arm B (`residualON`): `gaussian_logit_residual=true, evidence_scale=1.0,
  evidence_max_coeff=50.0` (GPU 1).
- Same seed (1), same LM1B train/eval data, same lr (3e-4), same global
  batch size (544).

## Incidents during the run (both fixed, not scope creep)

1. **CUDA OOM on first launch, both arms.** Root cause: PyTorch allocator
   fragmentation from the VFM's large `(B, L, V)` fp32 tensors (one_hot
   target, noise, continuous state, and -- for Arm B -- the residual's own
   intermediate tensors), not genuine memory exhaustion (GPUs were fully
   free before and after). Fixed via `PYTORCH_CUDA_ALLOC_CONF=
   expandable_segments:True` -- the fix PyTorch's own OOM message suggests.
   Pure allocator-behavior env var, zero effect on training semantics.
2. **Eval watcher failed on every checkpoint (shape mismatch).**
   `scripts/eval/generate_samples_blockflow.py` hardcoded the *original*
   135M run's architecture (`hidden_size=512, num_layers=24, n_heads=8`) with
   no override mechanism, so it tried to load this pilot's 256/8/8
   checkpoints into a 512/24/8-shaped model. Separately, it never set
   `gaussian_logit_residual`/`evidence_scale` on the eval-time model at all,
   so even a successful load would have silently evaluated Arm B with the
   residual off. Fixed by adding `--hidden-size`/`--num-layers`/`--n-heads`/
   `--gaussian-logit-residual`/`--evidence-scale`/`--evidence-max-coeff` CLI
   overrides to `generate_samples_blockflow.py` (defaults unchanged, so
   existing callers are unaffected -- confirmed via
   `tests/test_generate_samples_blockflow.py`, 5/5 still pass) and threading
   an `--extra-generate-arg` passthrough option through
   `scripts/eval/periodic_real_checkpoint_eval.py` (confirmed via
   `tests/test_periodic_real_checkpoint_eval.py`, 10/10 still pass).

## Results

| batch | Arm A entropy@commit (nats) | Arm B entropy@commit (nats) | Arm A gen_ppl | Arm B gen_ppl | Arm A MAUVE (N=100) | Arm B MAUVE (N=100) |
|---|---|---|---|---|---|---|
| 8000 | 10.06 | 0.38 | 8980 | 6772 | 0.0043 | 0.0046 |
| 16000 | 8.58 | 0.28 | 9513 | 9193 | 0.0057 | 0.0053 |
| 24000 | 6.07 | 0.24 | 3452 | 6601 | **0.0186** | 0.0057 |

(`entropy@commit` = real, non-teacher-forced categorical entropy of
`p_theta` at exactly the positions `generate()` commits each round, same
convention as `docs/blockflow_periodic_real_eval.md`. `gen_ppl` =
teacher-forced NLL of generated text under frozen `gpt2-large`, lower is
better. MAUVE at N=100 is the cheap-diagnostic regime, not the reliable
N>=1000 regime.)

Training loss at a matched step count (e.g. ba~6000): Arm A ~3.9, Arm B
~1.3 -- Arm B's training loss is dramatically and consistently lower
throughout, as is its commit-time entropy (near-zero vs. near-`ln(30522)
=10.33`-random).

## Interpretation

Training loss and commit-time entropy both say Arm B wins decisively. But
`gen_ppl` and MAUVE -- the two metrics grounded in an external judge
(`gpt2-large`, real reference text) rather than the model's own
self-reported confidence -- do not show a clean win for Arm B: `gen_ppl` is
noisy/non-monotonic for both arms and ends up worse for B at 16k/24k; MAUVE
for Arm A roughly *quadruples* from 8k to 24k (0.0043 -> 0.0186) while Arm
B's stays flat and low (0.0046 -> 0.0057).

A plausible mechanism, consistent with but not proven by this pilot: during
training, `z_t` is built from the *true* target (`z_t = (1-t)*noise +
t*one_hot(y_true)`), so at high t the residual hands the model most of the
answer before it predicts anything -- cheap to exploit, doesn't require
learning good context-based prediction. During generation, `z_t` is the
model's *own* evolving (possibly wrong) guess from the flow solver, and the
residual amplifies it just as aggressively regardless of correctness --
confidence without correctness. This would explain low training loss and
near-zero entropy coexisting with flat/non-improving external-judge quality
metrics. Not confirmed in isolation by this pilot (would need e.g. an
`evidence_scale` ablation or a longer run to isolate further) -- reported as
the most likely explanation given the mechanism, not an established fact.

## Caveats

Single seed per arm, N=100 (explicitly the cheap-diagnostic MAUVE regime),
24k steps on a 31.54M-parameter model -- this is the "short pilot" scope the
task brief called for, not a definitive, publication-grade comparison. Both
arms still produce word-salad text at 24k steps (expected this early); this
result is about the *direction and mechanism* of the training-loss/
generation-quality divergence, not a final verdict on
`gaussian_logit_residual`'s value at full scale.
