# P5-0 audit: the P4 8k shared-linear run vs. P3 MLP baselines

Read-only audit at HEAD `9cd188c16d25db25cd9670b2e268f7658578bcea`. No
production code or checkpoints modified. `git ls-files 'docs/*' '*p4*'
'*shared*'` confirms the current doc/script set: `blockflow_p4_config_audit.md`,
`blockflow_p4_shared_embedding_results.md`, `blockflow_p4_trajectory_findings.md`,
`scripts/eval/run_p4_0a_residual_sweep.py`,
`scripts/eval/run_p4_0b_trajectory_and_control.py`,
`tests/test_shared_linear_continuous_embedding.py`.

**No checkpoint beyond `ep0-ba8000-rank0.pt` exists for the shared-linear
run** -- verified via `ls -la` on
`/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs/blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/`
(only `best-rank0.pt`, `ep0-ba8000-rank0.pt`, `latest-rank0.pt` symlink). A
resume-to-24k attempt was started and explicitly killed at batch ~9060
before reaching another save point (`save_interval=8000ba`), so no partial/
corrupt checkpoint exists either.

## Table

| item | 8k shared-linear | P3 8k MLP OFF | P3 24k MLP OFF |
|---|---|---|---|
| Git SHA / checkpoint | this repo state; `blockflow_p4_armC_sharedlinear_residualOFF_8k/checkpoints/ep0-ba8000-rank0.pt` | `blockflow_p3_30M_commit16_residualOFF_24k/checkpoints/ep0-ba8000-rank0.pt` | same run dir, `ep0-ba24000-rank0.pt` |
| parameter count | **23.7M** (`train_discrete_denoiser.log:68,146`: "Num. parameters: 23.7M", logged at both the original launch and the later resume attempt) | 31,543,866 (31.54M, per `docs/blockflow_p4_config_audit.md`, re-derivable by direct instantiation) | same architecture, 31.54M |
| training steps / effective tokens | 8000 steps x 544 global batch x 128 length = 557,056,000 tokens | 8000 x 544 x 128 = 557,056,000 tokens | 24000 x 544 x 128 = 1,671,168,000 tokens |
| continuous_embedding_type | `shared_linear` (`.hydra/overrides.yaml`: `model.config.backbone_config.continuous_embedding_type=shared_linear`; resolved `.hydra/config.yaml:185`) | `mlp` (default, not overridden) | `mlp` |
| gaussian_logit_residual, lambda, cap | `false` (not set in overrides, default) | `false` | `false` |
| flow_scope, active_attention, commit_size | `next_block_only`, `isolated_blocks`, 16 (`.hydra/config.yaml:162,166,167`) | `next_block_only`, `isolated_blocks`, 16 (identical pin, confirmed unchanged at current HEAD in `configs/model/blockflow.yaml:17,20`) | same |
| num_flow_steps, do_sample, seeds, sample count | 16 steps (eval default), `do_sample=True` (hardcoded), seed=1 (training)/base_seed per eval call, **100 requested / 100 generated** (`samples_ba8000_n100.metadata.json`: `num_samples_requested: 100, num_samples_generated: 100`) | same eval defaults, same N=100 convention | same |
| loss, gen_ppl, entropy, repetition, MAUVE | train perplexity ~57-70 by ba8000; **entropy@commit 9.965 nats** (12,210 committed positions); **gen_ppl 9264.76** (mean_nll 9.134, 100/100 scored, 0 skipped-empty-or-single-token); **repetition: not measured** (see below); **MAUVE 0.00407 (N=100 screening)** | entropy 10.06; gen_ppl 8980; MAUVE 0.0043 | entropy 6.07; gen_ppl 3452; MAUVE 0.0186 |

## Comparability

All three evaluations used the same N=100 convention and, once corrected,
the same `flow_scope=next_block_only` (confirmed bit-identical to
`all_remaining` output under `isolated_blocks` attention per
`docs/blockflow_p4_trajectory_findings.md`'s deviation check) -- **these
numbers ARE directly comparable on generation settings**. The one real
confound: **23.7M vs. 31.54M parameters**. This is NOT a parameter-matched
comparison -- stated explicitly, not glossed over.

**Repetition was never measured for this specific Arm C eval.** Confirmed by
reading `scripts/eval/generate_samples_blockflow.py` and
`scripts/eval/periodic_real_checkpoint_eval.py` in full: neither computes
4-gram repetition or looping detection. That metric only exists in the
separate `scripts/eval/run_p4_0a_residual_sweep.py` (P4-0A), which was never
run against this specific checkpoint/eval pipeline. Reported here as "not
measured," not invented.

## Loader safety -- both checks passed, verified live

1. Loading the shared-linear checkpoint WITH
   `--continuous-embedding-type shared_linear`: `missing_keys: []`,
   `unexpected_keys: []` -- clean load, re-run live just now.
2. Loading the SAME checkpoint WITHOUT that flag (default `mlp`): **fails
   loudly**, `missing=['backbone.continuous_embed.net.0.weight',
   'backbone.continuous_embed.net.0.bias',
   'backbone.continuous_embed.net.2.weight']`, and the script's own
   `assert not metadata["missing_keys"]...` raises `AssertionError:
   Checkpoint did not load cleanly -- aborting rather than evaluating a
   wrongly-loaded model.` Confirmed: a shared-linear checkpoint cannot be
   silently reconstructed as `mlp`.

## Output head -- confirmed untied, plus one unrelated pre-existing finding

`_embed_continuous` (`src/backbone/dit_continuous.py:176-191`) only branches
on the continuous-INPUT path; it never touches `output_layer`. Separately,
reading `src/backbone/dit.py` in full: **`tie_word_embeddings` is accepted
by `DDiTFinalLayer.__init__` and stored as `self.tie_word_embeddings`, but is
never actually used anywhere in `forward` or `__init__` to share weights**
-- `self.linear = nn.Linear(hidden_size, out_channels)` is always
independently initialized (zeroed) regardless of this flag's value. This is
a **pre-existing condition, not introduced by P4-1** (grepped the whole
file; the flag is set `True` in `LM1B_BACKBONE_CONFIG` and all training
configs but has no effect currently) -- confirms the output head is
definitely untied in both modes, though for a different reason than
`continuous_embedding_type` (the tying flag itself is simply inert). Flagged
for awareness, out of scope to fix here.

## Discrepancy found vs. what this audit was told to expect

None of the expected facts failed re-verification. The one new,
not-previously-documented finding is the inert `tie_word_embeddings` flag
above.
