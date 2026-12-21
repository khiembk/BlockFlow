# P13a: fix OWT evaluation pipeline (no retraining)

## Scope and what was NOT touched

This task fixed evaluation-pipeline bugs discovered in the P13 GPT-2/
length-1024 OWT setup (commit `409060d`). Per the task's own constraint,
it does **not** touch the in-progress training run: no change to the
training objective, architecture, attention backend (SDPA, unchanged),
sampler (`ranked_first_hitting_grid`, `uniform_physical`, 16 Euler steps,
unchanged seeds/grouping), or the packed dataset. (Separately, the actual
training run itself was restarted mid-session at the user's explicit
request — see git history around this point — but that restart is
unrelated to the P13a evaluation-pipeline fixes described here, which
apply to whatever run is currently active.)

## 1. The core bug: unregistered eval-side tokenizer silently drops MASK ids

Training loads its tokenizer via `maybe_add_missing_special_tokens
(AutoTokenizer.from_pretrained("gpt2"))` (`scripts/composer_scripts/
train_discrete_denoiser.py`), which grows GPT-2's effective vocabulary
from 50257 to **50258** by registering `<|fim_middle|>` as
`mask_token_id=50257` (GPT-2 has no native mask token; this repo's shared
special-token utility adds one for compatibility with other model types,
even though SetFlow's continuous-flow objective never reads
`mask_token_id` operationally).

Every eval entry point (`generate_samples_setflow.py`,
`compute_gen_ppl_flm.py`) previously loaded the tokenizer via a bare
`AutoTokenizer.from_pretrained(name)` call -- **not** through the same
registration utility. Confirmed directly:

```python
>>> AutoTokenizer.from_pretrained("gpt2").decode([50257])
''   # silently empty -- no error, no warning
>>> registered_tok.decode([50257], skip_special_tokens=False)
'<|fim_middle|>'   # correct
```

A raw ID 50257 appearing anywhere in a generated sequence (or, in
principle, in a checkpoint's own packed data) would silently vanish from
decoded text with no error raised -- the same bug CLASS as the earlier
MAUVE-reference tokenizer bug fixed this session, now found in a second
place.

### Fix

`resolve_and_validate_tokenizer` (`generate_samples_setflow.py`) and
`resolve_and_validate_source_tokenizer` (`compute_gen_ppl_flm.py`):

- Load the tokenizer, then apply `maybe_add_missing_special_tokens` --
  the SAME registration call training uses.
- When a `--config-path` is available (always, for every periodic-eval
  call site), instantiate the checkpoint's ACTUAL `SetFlowConfig` (cheap:
  no weights, no GPU) and assert the resolved tokenizer's vocab size and
  every special id (`bos_token_id`, `eos_token_id`, `pad_token_id`,
  `mask_token_id`) agree with it EXACTLY. A mismatch raises loudly instead
  of silently mis-decoding.
- **Precision correction made during implementation**: the first version
  of this check compared against the raw `tokenization_config` dict
  (`cfg.model.config.tokenization_config`), which for BERT-family
  tokenizers holds the PRE-override generic resolution (`bos_token_id ==
  eos_token_id == 102`, both aliased to SEP) -- not the model's TRUE
  operative ids (`SetFlowConfig` overrides these to `cls_token_id=101`/
  `sep_token_id=102` for tokenizers with that distinction;
  `src/denoiser/setflow.py`). Fixed by instantiating the actual
  `SetFlowConfig` and comparing against ITS resolved `bos_token_id`/
  `eos_token_id`, which correctly gives 101/102 for BERT and 50256/50256
  for GPT-2.
- Both the serial (`generate_samples_setflow`) and parallel
  (`_worker_generate_shard`) generation paths call the exact same
  `resolve_and_validate_tokenizer` helper -- no separate/divergent logic
  for the two paths to drift out of sync (verified by a structural test,
  Sec 4).
- **GPT-2-large's scoring tokenizer is untouched**: `_get_eval_tokenizer`
  (`compute_gen_ppl_flm.py`) only aliases `pad_token = eos_token` (FLM/
  ELF's own convention for a tokenizer with no native pad token) -- it
  never calls the special-token registration utility, so its vocabulary
  stays at raw GPT-2's 50257, with no mask token added. Verified by test.
- Legacy BERT/128 checkpoints are unaffected: `maybe_add_missing_special_
  tokens` is a no-op for BERT (it already has a native `[MASK]` token), so
  nothing changes for LM1B runs. Confirmed by both a direct test and the
  full existing test suite (286 tests) passing unchanged.

### Metadata and diagnostics

- `generate_samples_setflow.py`'s output metadata now records
  `tokenizer`, `tokenizer_vocab_size`, `tokenizer_bos_token_id`,
  `tokenizer_eos_token_id`, `tokenizer_pad_token_id`,
  `tokenizer_mask_token_id`, and `mean_mask_id_fraction` (the mean, across
  all generated samples, of what fraction of each sample's continuation
  is the MASK id) -- **never suppressed, resampled, or replaced**, only
  reported, so a model still prone to emitting its own mask token (a
  training-stage artifact, not an eval-pipeline one) stays visible.
- `resolve_special_ids` (used for the `continuation_no_special_ids`
  diagnostic view) now includes `mask_token_id` alongside
  BOS/EOS/PAD/CLS/SEP.
- `_generate_one` asserts `len(raw_ids) == model.length` (1024 for OWT,
  including the leading BOS) on every sample -- a truncated/malformed
  sequence fails loudly rather than silently propagating into downstream
  metrics.

### A second, unrelated bug fixed along the way

Both `generate_samples_setflow.py` and `compute_gen_ppl_flm.py` call
`scripts.utils.register_useful_resolvers()` at import time to register the
custom OmegaConf resolver `make_tokenization_config` (needed to resolve
`cfg.model.config.tokenization_config`/instantiate `SetFlowConfig`).
OmegaConf raises if the same resolver name is registered twice in one
process -- harmless when only one of these modules was ever imported, but
real once `compute_gen_ppl_flm.py` also needed the same resolver and both
got imported together (e.g. inside a single test run). Fixed by making
`register_useful_resolvers` idempotent (a module-level guard flag) rather
than requiring every caller to coordinate who calls it first.

## 2. GenPPL and MAUVE correctness for OWT

### GenPPL

`compute_gen_ppl_flm.py` already had an `OWT_MAX_LENGTH = 1024` constant
and a fully tokenizer-agnostic valid-token-masking implementation (the
EOS/PAD masking logic operates entirely in the SCORING model's --
gpt2-large's -- own retokenized space, regardless of source tokenizer) --
no change needed to the scoring algorithm itself, only the tokenizer-
registration fix above plus wiring `--config-path`/`--source-tokenizer
gpt2`/`--max-length 1024` through automatically from the periodic
evaluator (Sec 3).

**Clean/diagnostic GenPPL** (a second, separately-labeled metric, never
substituted for the FLM-compatible one): reuses the existing,
already-correct `compute_gen_ppl.py` (`scripts/eval/compute_gen_ppl.py`),
which scores the already-clean-decoded `"samples"` text one sample at a
time with no batching -- this satisfies "use actual attention masks for
padding"'s underlying intent (never let padding contaminate a loss
computation) via a simpler mechanism (never padding at all, since nothing
is batched). Output is stored under `clean_ppl_summary` in each
checkpoint's manifest entry, clearly distinct from `ppl_summary` (the
FLM-compatible primary metric).

### MAUVE (`scripts/eval/robust_mauve_bootstrap.py`)

The previous reference-cache validation checked only `reference_size`,
`num_subsets`, `tokenizer`, and `skip_special_tokens` -- critically, it
**never validated `dataset_path` at all**. A reference built from LM1B
could be silently reused for an OWT invocation as long as those four
fields happened to coincidentally match, which is exactly the "silently
compare against the wrong dataset" failure mode the task flags.

Fixed:
- `fingerprint_dataset_path`: hashes every file's path/size/mtime under a
  dataset path (file or `save_to_disk` directory) -- catches a
  stale/rebuilt cache at the SAME path, not just a different path string.
- `infer_split_label`: derives a human-readable split label ("train" /
  "validation" / "test") from the dataset filename, stored and validated.
- `sequence_length` is now derived from the dataset itself (`len(dataset
  [0]["input_ids"])`) and passed through for validation.
- New identity fields validated on reuse: `dataset_path`,
  `dataset_fingerprint`, `split_label`, `sequence_length`,
  `reference_seed`, `mauve_seed` (previously NOT compared against the
  current invocation's `--reference-seed`/`--mauve-seed` at all --
  silently reusing a cached reference regardless of a changed seed
  request).
- **Grandfathering is scoped, not removed entirely**: a reference file
  whose `dataset_path` indicates OWT NEVER grandfathers a missing new
  field -- if it's missing, the reference is rejected and must be
  rebuilt. A pre-existing LM1B reference file (built before this fix,
  missing the new fields) keeps working via grandfathering, preserving
  backward compatibility with every prior P9-P12b result. Verified by
  tests for both directions (Sec 4).
- Tokenizer used for reference decoding is now also registered via
  `maybe_add_missing_special_tokens` (consistency with the generated-
  sample side, even though real corpus text practically never contains a
  model-only id).
- **Real-text diagnostics added**: `text_diagnostics` re-tokenizes decoded
  reference/generated text and reports mean entropy (nats), entropy
  ratio, and repeat-4 fraction -- the summary JSON now includes both
  `real_text_diagnostics` (computed on the reference corpus) and
  `generated_text_diagnostics` (computed on the model's samples), so the
  model's diversity is directly comparable to real text's own, not
  assumed.
- **Preliminary-vs-final labeling**: `is_preliminary` (`true` when
  `reference_size < 1000`) and an explicit `preliminary_warning` string
  are now included in every summary, per the task's "treat N=150 as
  preliminary, use N=1000 for final comparisons" instruction.

## 3. Run-specific periodic evaluation (`periodic_setflow_eval.py`)

- **Manifest/output paths default to the run's own directory**:
  `--manifest-path` now defaults to `<run-dir>/eval/manifest.json` when
  not given, replacing the old hardcoded `results/p9/manifest.json`
  default (which risked two unrelated runs silently sharing one
  manifest). Passing `--manifest-path` explicitly still works, for
  anyone who wants a different location.
- **`run_identity` fingerprint**: `compute_run_identity` captures
  `run_dir`, the resolved config's own SHA-256 hash, `num_samples`,
  `base_seed`, `num_flow_steps`, `planner`, `time_schedule`,
  `source_tokenizer`, `model_length`, and `eval_dataset_path`. Stored in
  the manifest on first write; on every subsequent invocation, compared
  against the current invocation's own identity. A mismatch means the
  manifest's previously-`"completed"` results do NOT count as covering
  the current run -- they are excluded from `done_batches` (triggering
  re-evaluation) rather than being silently trusted, and the OLD entries
  are left in place (not overwritten) so nothing is lost.
- **One generation, every metric reused**: `evaluate_checkpoint` now
  generates samples exactly once per checkpoint and reuses that single
  `samples.json` (raw IDs + decoded text) for ALL of: FLM-compatible
  GenPPL, clean/diagnostic GenPPL, raw entropy/repetition (aggregated
  directly from the per-record diagnostics `generate_samples_setflow.py`
  already computed -- no new computation), MAUVE, and NFE (already in
  `samples_metadata.mean_nfe`).
- **Explicit per-metric status, no silent "good enough"**: `result
  ["metrics_status"]` records `"ok"`/`"failed"` for each of `generate`,
  `gen_ppl_flm_compatible`, `gen_ppl_clean`, `entropy_repetition`,
  `mauve` independently. The overall `status` is `"completed"` ONLY when
  every requested metric succeeded; otherwise it's `"partial_<failed
  metric names>"` (e.g. `"partial_mauve"`), so a MAUVE timeout/crash
  doesn't silently mark the checkpoint "done" while missing that metric.
- **MAUVE reference reuse**: the run's OWN held-out eval split
  (`cfg.eval_dataset.dataset_path` -- exactly the right dataset for
  whichever family this run trained on, LM1B or OWT, with zero new CLI
  flags needed) is used as the MAUVE reference corpus, validated by
  `robust_mauve_bootstrap.py`'s own identity check (Sec 2) regardless of
  what's passed here.
- Legacy BERT/128 LM1B runs resolve unchanged (`resolve_run_config`
  returns `model_length=128`, `source_tokenizer='bert-base-uncased'`,
  `eval_dataset_path` pointing at the LM1B test cache -- verified by
  test).

### Deliberately NOT built in this task

- **Post-training 1024-sample FLM-style GenPPL + fixed 1000-sample MAUVE
  for selected checkpoints**: per the task's own instruction ("Do not
  launch any heavy evaluation that interferes with the training GPUs;
  use a separate evaluator when possible"), this remains a manual,
  separately-run procedure once training completes and specific
  checkpoints are chosen -- not new automation added to the periodic
  watcher. The existing manual workflow (as already used this session for
  ba130000/ba190000/ba200000 N=1000 comparisons) continues to apply.

## 4. Tests

32 new tests across 4 files, all passing, plus the full existing suite
(286 tests total) passing unchanged:

- **`tests/test_p13a_tokenizer_consistency.py`** (9 tests): raw ID 50257
  round-trip (both the confirmed-present upstream bug and the fix),
  `generate_samples_setflow`/`compute_gen_ppl_flm` tokenizer resolution
  against the live OWT run's real config, mismatch rejection, legacy BERT
  path unaffected, GPT-2-large scoring tokenizer unchanged (vocab stays
  50257, no mask registration), and a structural test confirming
  `_worker_generate_shard` (parallel path) calls the same validated
  resolver as the serial path (no separate `AutoTokenizer.from_pretrained`
  call to drift out of sync).
- **`tests/test_p13a_decode_conventions.py`** (6 tests): a synthetic
  sequence with BOS + two real tokens + an INTERNAL EOS + a real token +
  MASK + a real token decodes with every special token retained (FLM-
  compatible) or every one stripped (clean); the internal EOS doesn't
  truncate or vanish; full-length (1024-position) retention logic.
- **`tests/test_p13a_mauve_reference_identity.py`** (10 tests): an LM1B
  reference rejected for an OWT invocation (the specific bug this task
  targets), wrong sequence length/seed/mauve-seed/reference-size/
  skip-special-tokens each independently rejected, an OWT reference
  missing the new identity fields rejected (never grandfathered), a
  legacy LM1B reference missing the new fields still accepted
  (grandfathered, backward-compatible), plus direct tests of the
  fingerprint/split-label helper functions.
- **`tests/test_p13a_periodic_eval_config.py`** (7 tests): the OWT run
  resolves `max_length=1024`/`source_tokenizer='gpt2'`/an OWT (not LM1B)
  eval dataset; the LM1B run resolves `max_length=128`/
  `source_tokenizer='bert-base-uncased'`/an LM1B eval dataset unchanged;
  run-identity fingerprints differ correctly across runs/sample-counts and
  are stable for identical invocations; the manifest-path default is
  confirmed run-specific (no more hardcoded `results/p9/...`).

## 5. Smoke verification

No compatible checkpoint existed yet at the time these fixes were made
(the training run had just been (re)started -- see Sec "Scope" above), so
per the task's own instruction ("run unit tests now and wait for the
first scheduled checkpoint... do not interrupt training or force a new
checkpoint merely for this smoke test"), the full unit-test suite above
was run instead of a GPU smoke eval, and the corrected
`periodic_setflow_eval.py` watcher was launched (polling, not blocking)
to automatically run the full corrected pipeline (generation + both
GenPPL conventions + entropy/repetition + MAUVE) the moment the first
4,000-step checkpoint saves, without any manual intervention or forced
checkpoint.

<!-- SMOKE_EVAL_RESULTS_PLACEHOLDER -->

## 6. Files changed

- `scripts/eval/generate_samples_setflow.py`: tokenizer registration +
  validation, MASK-id diagnostics, full-length assertion.
- `scripts/eval/compute_gen_ppl_flm.py`: tokenizer registration +
  validation, optional `--config-path`, tokenizer provenance in output.
- `scripts/eval/robust_mauve_bootstrap.py`: full reference identity
  validation (dataset path/fingerprint/split/length/seeds), real-text
  diagnostics, preliminary/final labeling.
- `scripts/eval/periodic_setflow_eval.py`: run-specific manifest default,
  run-identity fingerprint, full per-checkpoint metric suite (both GenPPL
  conventions, entropy/repetition, MAUVE, NFE), explicit per-metric
  status.
- `scripts/utils.py`: idempotent `register_useful_resolvers`.
- 4 new test files (32 tests total).
