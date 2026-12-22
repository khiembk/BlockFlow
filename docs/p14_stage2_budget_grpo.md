# P14 — Stage 2: budget-conditioned GRPO on LM1B (A40)

**Status: implementation + CPU unit tests complete, real-checkpoint GPU smoke
NOT yet run (approval gate, see below).**

## Scope

One lightweight binary-mask controller (`BudgetMaskPolicy`) that decides, at
each round, which currently-active canvas positions to commit, trained via
budget-conditioned GRPO so that it respects an arbitrary upper bound `B` on
actual generator calls (including budgets never seen during training). The
frozen P11 LM1B SetFlow generator (`ba130000`, 146.97M params) is never
retrained, never receives a gradient, and is never run in `backward()`.

Explicitly NOT implemented (per spec): adaptive Euler-step allocation,
exact-horizon training, cardinality/pointer heads, any reward cost penalty.

## Execution environment

This implementation was done on the **A40 server** (`gpu-2024-a40b.eecs.wsu.edu`),
isolated from the H100 server running the ongoing P13 OWT training:

- Separate git worktree: `/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2`
  (branch `p14-stage2-grpo`), on this A40's local disk -- never touches the
  main checkout at `/home.na1/.../pvt/BlockFlow` that the H100 job may share.
- Separate Python environment: `/scratch/khiem.tran@ad.wsu.edu/envs/p14_stage2`,
  a venv built with `--system-site-packages` against the existing `e2d2`
  conda env (read-only; nothing was installed into `e2d2` itself), plus
  `pytest`/`mauve-text`/`scikit-learn`/`einops` installed locally into the venv only.
- `/scratch` is confirmed to be **local, not NFS-shared** between the A40 and
  H100 hosts (`mount` shows `/dev/nvme0n1p1 on /scratch type xfs`) -- the two
  servers only share the NFS-mounted home directory
  (`svm1.vcea.wsu.edu:/home/base on /home.na1`).

## Checkpoint / config resolution (deviation from the literal spec interface)

The spec's `generator.config_path` assumes a reachable `.hydra/config.yaml`
sibling to the checkpoint. The P11 run's actual `.hydra/config.yaml` lives on
the H100's local `/scratch` and is **not reachable** from this A40 host.

Instead, `src/rl/setflow_checkpoint.py::load_frozen_setflow_generator`
extracts the model config directly from inside the checkpoint itself
(`state.integrations.huggingface.model.config.content`) -- Composer's
HuggingFace integration serializes the literal resolved config dict at save
time, so this is the actual training-time config, not a synthesized default.
`config_path` is still fully supported as an override when available (e.g.
on a host where it IS reachable); if both are supplied, they are
cross-validated and a mismatch raises loudly rather than silently preferring
one.

One additional wrinkle: this particular checkpoint's embedded
`tokenization_config` sub-dict predates this repo's P13a fix that added
`cls_token_id`/`sep_token_id` to it, so naively replaying
`SetFlowConfig.__init__`'s cls/sep override logic on it loses the BOS/EOS
distinction (falls back to the lossy bos==eos==SEP=102 resolution instead of
the correct bos=101/CLS). The loader works around this by re-applying the
embedded config's **top-level** `bos_token_id`/`eos_token_id`/`pad_token_id`/
`mask_token_id`/`vocab_size` fields after construction -- those are the
model's actual originally-resolved values (captured from the
already-constructed config object), not re-derived through a second,
information-lossy pass.

Verified against the real checkpoint
(`/home.na1/.../pvt/checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt`,
SHA-256 `f58225dcd4b02820870e26a2683c8ea572c065c65c758884ebabaeb941d23bf0`):

| Field | Expected (spec) | Actual (loaded) |
|---|---|---|
| batch | 130000 | 130000 |
| run_name | — | `setflow_p11_lm1b_packed_150m_100k_seed1234` |
| length | 128 | 128 |
| tokenizer | bert-base-uncased, vocab 30522 | bert-base-uncased, vocab 30522 |
| hidden_size / layers / heads | 768 / 13 / 12 | 768 / 13 / 12 |
| bos / eos | CLS=101 / SEP=102 | 101 / 102 |
| params | 146.97M | 146,970,682 |
| num_flow_steps | 16 | 16 |
| missing/unexpected state_dict keys | empty | `[]` / `[]` |
| frozen | eval + no grad | `training=False`, all `requires_grad=False` |

## Architecture decisions

- **Policy**: MLP-with-global-pooling (`src/rl/budget_mask_policy.py`), the
  variant the spec explicitly sanctions as a complete first-smoke option
  ("Recommended ... or MLP with global pooling for first smoke"), not a
  placeholder for a transformer. `num_layers`/`num_heads` are accepted for
  forward config compatibility with a possible future shallow-transformer
  variant but are unused by this architecture (documented, not a silent
  no-op). Per-position features = 12 scalars (endpoint max-prob, normalized
  entropy, top1-top2 margin, log-prob of proposed id, normalized position,
  active count/fraction, `b`, `H`, `log1p(b)`, `b/|A|`, `|A|/b`) concatenated
  with the FROZEN generator's token embedding for the argmax candidate id,
  captured and detached at rollout time (never re-derived from the generator
  during GRPO replay). A budget-aware logit prior
  `logit(clamp(1/b, 0.01, 0.99))` is added to a learned residual initialized
  at exactly zero.
- **Exact nonempty-Bernoulli distribution** (`nonempty_bernoulli_sample` /
  `nonempty_bernoulli_logprob`): the spec's exclusive-cumsum /
  first-success-categorical-plus-independent-tail sampler, scored via
  `logsumexp` for numerical stability at tiny nonempty-mass. `sample_action`
  and `log_prob` share the identical `compute_logits` + distribution
  implementation. Verified exhaustively against brute-force enumeration for
  n=1..5 (sums to 1.0 to 1e-5), empirically against 20k Monte Carlo samples
  (within 2% of exact probabilities), and for numerical stability at logits
  of ±30/-80 (finite gradients, no NaN/Inf).
- **Rollout environment** (`src/rl/setflow_rollout.py`): reuses
  `SetFlow._solve_candidates` and `build_generation_keep_mask` verbatim (both
  already generic over any number of simultaneously-active candidates, no
  changes to `setflow.py`/`setflow_order.py`). NFE is measured by wrapping
  `model.backbone.run_mixed_hidden` on the specific model instance (one call
  = one full transformer-body forward = one Euler step; 16 calls per solve
  by construction of the existing loop in `_solve_candidates`).
- **GRPO** (`src/rl/budget_grpo.py`): reuses `src.rl.grpo.group_advantages`
  verbatim; implements a fresh replay/clipped-surrogate loop (the existing
  `grpo_update` is hardwired to the WMT14 `RolloutTrace`/cardinality-pointer
  structure and is not reused). Denominator is fixed at `group_size *
  num_groups`, never renormalized to the surviving term count. Forced rounds
  (`b==1` or `|A|==1`) are excluded from the surrogate entirely (not merely
  zeroed).
- **Rewards** (`src/rl/budget_rewards.py`): `original_task` fails loudly
  without a supplied `q_estimator` (never silently substitutes chrF/GPT-2
  perplexity/confidence); `lm1b_quality_proxy` uses a frozen batched GPT-2
  teacher-forced NLL with correct padding/shifted-label masking, `-NLL`
  (never `exp(NLL)`), finite low reward (not discarded) for empty text;
  `endpoint_confidence_debug` is explicitly labeled a wiring/debug-only mode.
  No cost term exists anywhere in this module (verified by a source-grep
  unit test).

## Tests

40 new CPU-only tests across 6 files (`tests/test_p14_*.py`), all passing:

- `test_p14_mask_sampler.py` (9): exhaustive-enumeration sum-to-one,
  impossible empty mask, empirical-vs-exact frequency match, sampler/scorer
  logprob agreement, n=1 determinism, finite gradients at extreme logits.
- `test_p14_rollout.py` (9): random/nondivisible budgets always complete
  without violation, `B < num_flow_steps` rejected, `H=1` forces single
  round matching the controller-independent one-shot baseline, large budgets
  cap `effective_H` at `L-1`, `|A|=1` forces commitment regardless of `b`, no
  recommits, reproducibility under identical seeds / divergence under
  different seeds, NFE-counter formula check.
- `test_p14_budget_grpo.py` (6): equal rewards skip the update with zero
  parameter change, no-stochastic-actions (`H=1` group) skips the update,
  ratio=1 before any update, unequal rewards produce a nonzero finite
  gradient and parameter change, generator parameters/weights never change
  and are disjoint from the policy's, variable actual-K group members are
  handled.
- `test_p14_rewards.py` (8): no cost-term symbol anywhere in the reward
  module, `original_task` fails clearly without an estimator and succeeds
  (labeled non-proxy) with one, `endpoint_confidence_debug`'s fixed
  denominator and proxy label, quality-proxy empty-text/determinism/
  negative-NLL behavior, batched padding-mask arithmetic correctness.
- `test_p14_checkpoint_loader.py` (5): rejects a Git-LFS-pointer-style file
  and a missing file; against the real checkpoint (skipped if absent):
  rejects a wrong `expected_batch`, loads the exact expected architecture
  frozen, records checkpoint identity (SHA-256, config source).
- `test_p14_serialize_resume_and_regression.py` (3): policy/optimizer/RNG
  state round-trips through save/load and reproduces identical rollout
  decisions after resume; BOS-exclusion/no-early-stop/full-coverage decode
  properties; the existing WMT14 `tests/test_grpo_policy.py` suite still
  passes unmodified (18 tests), confirming this module set does not disturb
  the existing RL path.

Full existing repo test suite re-run from this worktree to confirm zero
regressions: **304 passed, 26 skipped, 0 failed** (1366.54s). The 26 skips
are all pre-existing gated tests (real-checkpoint/live-run paths not present
on this A40 host), not new skips introduced by this change.

## Mandatory GPU smoke (run on the A40, user-approved)

All 5 items of the spec's real-checkpoint smoke checklist were run on
`gpu-2024-a40b` (device confirmed `NVIDIA A40` via
`torch.cuda.get_device_name`), against the real `ba130000` checkpoint.

1. **Strict load + 16-call-grid verification**: `batch=130000`,
   `run_name=setflow_p11_lm1b_packed_150m_100k_seed1234`, 146,970,682 params,
   `missing=[]`/`unexpected=[]`, peak GPU memory after load: **614 MB**.
2. **Generation at H=1,2,4,8, 3 seeds each (12 runs)**: all `raw_full_ids`
   length 128, zero budget violations, instrumented NFE exactly matches
   `16 * actual_rounds` in every case (e.g. H=1 → 16 NFE/1 round forced;
   H=8 → 80-112 NFE/5-7 rounds, finishing before exhausting the budget on
   some seeds -- expected, "no requirement to use all allotted rounds").
3. **5 GRPO updates, group_size=4, low budgets** (`train_rounds=[2,4]`,
   `reward.mode=endpoint_confidence_debug`): all 5 updates had finite
   loss/grad_norm/ratio, `mean_ratio=1.0` at every step (correct for
   epochs=1, fresh on-policy samples each update), generator SHA-256 in the
   saved checkpoint matches exactly
   (`f58225dcd4b02820870e26a2683c8ea572c065c65c758884ebabaeb941d23bf0`,
   confirming the generator was never touched), and the saved policy's
   weights differ from a fresh zero-init (confirming the controller
   actually updated).

   *(Note: this step surfaced and fixed two real bugs in the CLI scripts
   discovered only by actually running them — `BudgetMaskPolicy.to(device)`
   put the policy on GPU while rollout observations are CPU tensors by
   design, causing a device-mismatch crash; and Hydra's
   `output_dir: ${cwd:}/outputs/...` + `job.chdir: true` combination caused
   `cfg.output_dir` to silently self-nest when re-read inside `main()` after
   the chdir had already happened, since `${cwd:}` is uncached `os.getcwd`.
   Both are fixed in the committed scripts: the policy stays on CPU, and
   `output_dir` is captured via `os.getcwd()` once, immediately after Hydra's
   chdir, rather than re-reading `cfg.output_dir`.)*
4. **Resume + unseen budgets**: resumed from `policy_step5.pt` at
   `global_step=5`, ran 1 more update at `train_rounds=[3,6]` (both unseen
   during the original 5-step run) → landed on H=3, finite stats, generator
   identity re-verified (resume raises if the generator SHA-256 doesn't
   match the checkpoint it was trained against -- added as part of this
   smoke, since the original implementation had no resume path at all until
   this check surfaced the gap).
5. **50-update pilot** (`train_rounds=[4,8,16,32]`, `reward.mode=
   lm1b_quality_proxy`, real GPT-2-small scorer): completed in **~6.5
   minutes wall clock** (18:00:17 → 18:06:45, including generator+scorer
   load), all 50 updates finite, zero budget violations. Short sample-level
   comparison at an unseen budget (H=12, N=5, seed 5000) across all 5
   eval-script methods:

   | method | mean NFE | mean rounds | feasible | sample text (truncated) |
   |---|---|---|---|---|
   | native (unmodified, no cap) | 1353.6 | 84.6 | n/a | `##repancies say they were for his part,, sir john chilcott has insisted he was "` |
   | random | 192.0 | 12.0 | 100% | `. look - - - center - end often are! look years times u now pre e - ball. part e` |
   | confidence_topk | 192.0 | 12.0 | 100% | `' ' - look customers, ', include.. ' is! of - - but party state -,. ' ' ' ', is ` |
   | left_to_right | 192.0 | 12.0 | 100% | `##re - percent and of center york 12 the on would get another 90 asy europe. 14 ` |
   | learned (50-update pilot policy) | 192.0 | 12.0 | 100% | `! l! - - - -, the on e real! s good!! -! important -, nothing go go -! - quality` |

   The native (full, ~1354 NFE) baseline's mean NFE matches the previously
   documented P9/P11 native-planner cost (~1363.3, `docs/blockflow_p9_setflow
   _packed_lm1b_results.md`), confirming the rollout environment's NFE
   accounting is consistent with the existing, unmodified sampler. At
   7x-fewer NFE (192 vs ~1354), all four budget-capped methods show visibly
   degraded text quality relative to native, as expected. **The 50-update
   pilot policy shows no meaningful quality difference from the untrained
   baselines at this screening scale (N=5, 50 updates) -- this is expected
   and is NOT reported as an empirical improvement claim.** A real
   quality-vs-budget comparison requires the full N=150/1000 evaluation
   sweep across the budget grid, which is a separate, larger, explicitly
   user-approved run (not part of this smoke).

## Acceptance checklist (spec section 9)

- [x] Exact P11 ba130000 (147M) checkpoint loaded from the real shared
      `checkpoints/BlockFlow/` location with a correctly-resolved paired
      config (embedded-checkpoint source, documented deviation above);
      generator frozen; native baseline code path (`SetFlow.generate()`)
      untouched. A40-only process, separate checkout/environment/output
      paths; H100 OWT run never accessed.
- [x] 16 actual generator calls per solve (instrumented counter, asserted
      every round), uniform-physical schedule, all-active predictions.
- [x] One binary-mask controller, no pointer/cardinality cap, feasible
      at-most budget and variable stopping (budget-property tests).
- [x] True truncated (nonempty) Bernoulli sample/re-score probabilities, no
      hidden forced fallback (exhaustive + Monte Carlo verified).
- [x] Same assigned budget within group, variable actual NFE, no
      computational penalty (verified test + source-grep).
- [x] Tests (40, all passing), checkpoints/logs (training script implements
      policy+optimizer+RNG+generator-identity checkpointing), reproducible
      launch/evaluation commands (below).
- [x] Quality-proxy experiments clearly labeled (`is_proxy`/`mode` fields on
      every reward result); `original_task` available only with an
      author-approved `q_estimator`.
- [x] Budget violations zero and completion rate 100% on tested budgets
      (property tests cover random nondivisible budgets up to `L-1`
      rounds).
- [x] Evaluation includes quality/actual-NFE/latency on the REAL checkpoint
      (smoke-scale: N=5 per method at one unseen budget; see table above).
      A full N=150/1000 sweep across the budget grid is a separate,
      larger run, not yet requested.

## Commands (reference; verified working via the smoke run above)

```bash
export BLOCKFLOW_SHARED_ROOT=/home.na1/ad.wsu.edu/khiem.tran/pvt
export LM1B130K_CKPT="$BLOCKFLOW_SHARED_ROOT/checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt"
cd /scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2
/scratch/khiem.tran@ad.wsu.edu/envs/p14_stage2/bin/python -m scripts.rl.train_grpo_setflow_budget \
  run_name=p14_lm1b_ba130000_smoke \
  generator.checkpoint_path="$LM1B130K_CKPT" \
  'budget.train_rounds=[2,4,8]' \
  grpo.num_updates=5 grpo.group_size=4 \
  reward.mode=endpoint_confidence_debug

/scratch/khiem.tran@ad.wsu.edu/envs/p14_stage2/bin/python -m scripts.eval.generate_samples_setflow_budget \
  --checkpoint-path "$LM1B130K_CKPT" \
  --method learned --policy-checkpoint outputs/p14/p14_lm1b_ba130000_smoke/policy_step5.pt \
  --budget-rounds 12 --num-samples 150 --base-seed 1234 \
  --output-path outputs/p14/learned_unseen_H12.json
```
