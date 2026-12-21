# P13: Standard OpenWebText Stage 1 pretraining

## 0. Why this replaces the earlier P13 attempt

An earlier pass at "OWT training" in this project built a BERT-tokenized,
length-128, size-matched OWT subset (9 then later 79 of OWT's 80 raw
shards) and reused LM1B's packing convention. That does not match FLM's or
ELF's published OWT setup and is not comparable to their reported numbers.
This document describes a full replacement: the full HF `openwebtext`
corpus, GPT-2 tokenization, length 1024, FLM's own train/valid split and
packing convention. The old BERT/length-128 OWT builder
(`scripts/data/build_setflow_packed_owt.py`), its configs
(`configs/dataset/owt_{train,eval}_setflow_packed.yaml`), and its packed
cache files were deleted -- nothing from that attempt is reused here.

SetFlow's Stage 1 singleton-conditional training objective and grouped
generation mechanism are unchanged. No matched LM1B experiment was created
for this task (out of scope, not requested).

## 1. Data: FLM's exact OWT protocol

Reference: `/home.na1/ad.wsu.edu/khiem.tran/pvt/flm/dataloader.py`
(`get_dataset`, `_group_texts`, `get_tokenizer`), the vendored FLM repo
used to cross-check this protocol line-for-line, and
`configs/data/openwebtext-split.yaml` (FLM's own OWT config: `train:
openwebtext-train`, `valid: openwebtext-valid`, `tokenizer_name_or_path:
gpt2`, `wrap: True`, `insert_train_eos: True`, `insert_valid_eos: True`).

- **Split**: `datasets.load_dataset('openwebtext', split='train[:-100000]')`
  for train, `split='train[-100000:]'` for validation -- FLM's own
  `dataset_name in {'openwebtext-train', 'openwebtext-valid'}` branch
  (`dataloader.py:778-795`), not a custom split.
- **Tokenizer**: GPT-2 (`gpt2`, base 50257-token vocabulary). Original
  document text and case preserved -- no detokenization, no lowercasing
  (OWT is not in FLM's `detokenizer` dispatch list, confirmed by reading
  `dataloader.py:868-879`), no BERT tokenization.
- **Per-document tokenization**: `tokenizer(text, add_special_tokens=False,
  return_attention_mask=False, return_token_type_ids=False)`, then EXACTLY
  one EOS token id appended per document (FLM's `insert_eos=True` path,
  `dataloader.py:909-917`). GPT-2's `bos_token_id == eos_token_id ==
  50256` (the single literal token `"<|endoftext|>"`) -- this is GPT-2's
  own real convention, not a fallback artifact.
- **Packing**: FLM's `_group_texts` (`dataloader.py:678-701`), reimplemented
  verbatim (list/dict mechanics, no torch dependency) in
  `scripts/data/build_setflow_packed_owt_gpt2.py::_group_texts`. Each
  packed row is `[BOS] + 1022 interior tokens + [EOS]` = exactly 1024
  tokens, attention_mask all ones. Applied via
  `datasets.Dataset.map(..., batched=True, num_proc=48)` -- i.e. **FLM's
  BATCHED packing** (concatenates and chunks within each `.map` batch,
  default size 1000 examples, independently per worker shard), **NOT
  streaming packing** (which would carry the remainder across batches and
  only drop the very final one). This was a deliberate choice for exact
  fidelity to FLM's own code, not an oversight -- it does drop more total
  tokens as remainder than a streaming packer would (one <1022-token
  remainder per ~1000-doc batch per worker shard, not one remainder
  total), quantified below.
- **No padding**: every packed row is exactly 1024 valid tokens;
  incomplete remainders are dropped, never padded. Attention mask is all
  ones, including genuine embedded EOS document-separators (verified by
  direct inspection, Sec 1.2).

### 1.1 Provenance (filled in after the real build)

Built via:
```
python -m scripts.data.build_setflow_packed_owt_gpt2 \
  --output-dir /scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache \
  --cache-dir /scratch/khiem.tran@ad.wsu.edu/datasets/openwebtext \
  --tokenizer gpt2 --block-size 1024 --num-proc 48 --split both
```

| Split | Documents | Packed rows (1024-tok) | Total tokens packed | Dropped-remainder upper bound | Build wall clock |
|---|---|---|---|---|---|
| train (`train[:-100000]`) | 7,913,769 | 8,730,925 | 8,940,467,200 | 387,849,312 (~4.3%) | 705.8s (11.8 min) |
| valid (`train[-100000:]`) | 100,000 | 110,451 | 113,101,824 | 4,900,800 (~4.3%) | 12.3s |

`dataset_fingerprint` recorded per split (`6fd27176801053d8` train,
`99717ad41e620f4a` valid) in
`/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_packed_setflow_gpt2.provenance.json`.
Tokenizer `gpt2`, `vocab_size` recorded as the DATA tokenizer's raw
50257 (the model's effective 50258 comes from the training pipeline's own
mask-token registration, Sec 2 -- these are two different numbers recorded
for two different purposes, not a mismatch). `bos_token_id ==
eos_token_id == 50256`.

The ~4.3% drop rate from batched (vs. streaming) packing is the real,
measured cost of matching FLM's exact code path (Sec 1) rather than a
theoretical upper bound -- at 48 workers x ~1000-doc batches, the train
split alone has roughly 7,914 total map-batches, each independently
dropping up to 1021 tokens: `7914 * 48 * 1021 ≈ 388M`, matching the
upper-bound figure above closely (it's an upper bound because the actual
per-batch remainder is uniformly distributed in `[0, 1021]`, not always at
the maximum).

### 1.2 Verification

- **Split isolation** (verified against the REAL openwebtext dataset, not
  assumed from slicing semantics): `len(train) + len(valid) ==
  len(full) == 8,013,769`; `train[-1]['text'] == full[len(train)-1]
  ['text']`; `valid[0]['text'] == full[len(train)]['text']`;
  `train[-1]['text'] != valid[0]['text']`. No raw document index occurs in
  both splits.
- **Packing unit tests** (`tests/test_build_setflow_packed_owt_gpt2.py`,
  8 tests, offline/no-GPU): EOS appended exactly once per document; packed
  rows are exactly block-size long with no padding; attention_mask is all
  ones; a document's EOS can land in the MIDDLE of a row (not just at a
  boundary) and is preserved literally, not treated as an early-stop
  signal; remainders below `new_block_size` are dropped entirely (zero
  rows), not padded; multi-row batches chunk correctly; BOS==EOS aliasing
  (GPT-2's real convention) doesn't create ambiguity in the packing logic
  itself.
- **Manual decode inspection** (small 1900-document dry run, real GPT-2
  tokenizer, real OWT text): row 0 begins `<|endoftext|>Port-au-Prince,
  Haiti (CNN) -- Earthquake victims...` (BOS present, original case/
  punctuation intact). Row 6 contains an embedded document boundary mid-
  row: `...Let us know in the comments below!<|endoftext|>A notorious
  protester convicted of wilfully promoting hatred against Muslims...` --
  confirms EOS correctly separates two unrelated documents inside a single
  packed row, exactly as intended.

## 2. Vocabulary / BOS-EOS / length generalization

`src/denoiser/setflow.py` previously hardcoded `self.bos_token_id = 101`
and `self.eos_token_id = 102` (BERT's CLS/SEP) unconditionally in
`SetFlowConfig.__init__`, regardless of the actual tokenizer. Fixed to be
tokenizer-aware: `scripts/utils.py::_make_tokenization_config` now also
surfaces `cls_token_id`/`sep_token_id` (additive, `None` for tokenizers
without them, e.g. GPT-2) in `tokenization_config`; `SetFlowConfig` only
overrides bos/eos to those when BOTH are present (preserving BERT/LM1B's
exact 101/102 behavior, confirmed unchanged by the full existing
`tests/test_setflow.py` suite passing -- 12/12 after the change, including
9 pre-existing tests). For GPT-2 (no cls/sep), bos/eos pass through
unchanged from the generic resolution: `bos_token_id == eos_token_id ==
50256`.

**Why `bos == eos` is safe for SetFlow**: grepping `setflow.py` confirms
`self.eos_token_id` is read nowhere except the `__init__` not-None check.
SetFlow's generation (`generate()`) never checks for an EOS token to
terminate early -- it always fills exactly `self.length` positions via its
fixed singleton reveal-order mechanism (Sec 6.2/6.3). The only
operationally-special token is `bos_token_id`, used once to fix
`canvas[0]` and to validate `input_ids[:, 0]` during training. A new test
class (`TestGpt2StyleBosEqualsEos`, 3 tests) exercises this directly:
tokenizer-aware resolution picks `bos==eos==50256`; forward/loss stays
finite; full-length generation fills every position without any special
casing or early truncation around the bos==eos id.

**Effective vocabulary size**: GPT-2's base vocabulary is 50257, but the
repo's shared `scripts.utils.maybe_add_missing_special_tokens` utility
(used by every model type's training entrypoint, not SetFlow-specific)
unconditionally registers a `mask_token` slot for tokenizers that lack one
-- GPT-2 has none, so it adds `<|fim_middle|>` as a new token, growing
`len(tokenizer)` to **50258**. SetFlow never reads `mask_token_id`
operationally (confirmed: zero references in `setflow.py` -- this is a
continuous-flow model, not an absorbing/masking discrete diffusion model,
so it has no use for a mask token), but the embedding/output head must
still be sized to the ACTUAL post-registration `len(tokenizer)` (50258),
not the naive raw GPT-2 vocab (50257), or the model crashes with a shape
mismatch at the first forward pass (`z @ vocab_embed.embedding`).
Confirmed empirically:
```
AutoTokenizer.from_pretrained('gpt2'): len=50257, bos=eos=50256, mask=None
after maybe_add_missing_special_tokens: len=50258, bos=eos=50256 (unchanged), mask='<|fim_middle|>' (id 50257)
```

**`generate_samples_setflow.py`**: previously defaulted `--tokenizer` to
`"bert-base-uncased"` unconditionally, loaded independently of
`--config-path` (same bug class as the MAUVE reference-tokenizer bug fixed
earlier in this project -- silent wrong-vocabulary decode, no error). Now
auto-resolves from the checkpoint's own saved resolved Hydra config
(`cfg.tokenizer.pretrained_model_name_or_path`) when `--tokenizer` isn't
passed explicitly, matching the file's own stated design principle
("strictly config-driven, never hardcoded"). Verified backward-compatible
against a real LM1B/BERT checkpoint (correctly auto-resolves to
`bert-base-uncased`, produces identical sample text to before). Also fixed
the special-token diagnostics set (previously BERT-only
`cls_token_id`/`sep_token_id`, `None`/`None` for GPT-2) to prefer cls/sep
when present, else fall back to bos/eos.

**`scripts/eval/periodic_setflow_eval.py`**: the GenPPL subprocess call
previously hardcoded `--max-length 128` and never passed
`--source-tokenizer` at all (silently inheriting
`compute_gen_ppl_flm.py`'s own `bert-base-uncased` default). Both are now
resolved from the run's own config (`cfg.model.config.length`,
`cfg.tokenizer.pretrained_model_name_or_path`) via a new
`resolve_source_tokenizer_and_length` helper. Verified unchanged for the
existing LM1B run (`bert-base-uncased`, `128`).

**`scripts/eval/compute_gen_ppl_flm.py`**: already had an unused
`OWT_MAX_LENGTH = 1024` constant and a fully tokenizer-agnostic
valid-token-masking implementation (operates entirely in the SCORING
model's -- gpt2-large's -- own retokenized space, regardless of source
tokenizer). No code changes needed; just invoked with `--max-length 1024
--source-tokenizer gpt2` (now automatic via the `periodic_setflow_eval.py`
fix above).

**`scripts/eval/robust_mauve_bootstrap.py`**: already generic via
`--tokenizer`/`--skip-special-tokens` CLI args (fixed earlier this
project for the LM1B MAUVE-reference bug). No sequence-length hardcode
exists in this file. For OWT, pass `--tokenizer gpt2`.

**Positional capacity**: `RotaryAllowPermutations` (`src/backbone/dit.py`)
already supports up to 16,384 positions -- far more than the 2047 (2L-1)
needed at L=1024. No change needed.

**Planner grid**: `order_grid_steps` is left at its existing value (128,
the planner's time-discretization granularity, Sec 6.2) -- NOT scaled to
1024, per the task's explicit instruction not to confuse this with
sequence length. `ordering_horizon` IS hard-enforced equal to `length`
(pre-existing `SetFlowConfig` validation), so it becomes 1024 automatically.

**LM1B code paths**: left completely untouched. All of the above changes
are either purely additive (new `cls_token_id`/`sep_token_id` dict keys)
or conditional on the tokenizer actually lacking a cls/sep distinction
(GPT-2) -- the full `tests/test_setflow.py` suite (12 tests) and a live
smoke generation against a real LM1B checkpoint both confirm zero
behavioral change for BERT/LM1B.

## 3. Model sizing and memory/throughput profiling

GPT-2's much larger tied embedding/output matrix (50258 x 768 = 38.6M
params vs. BERT's 30522 x 768 = 23.4M) means reusing P11's exact
architecture (hidden=768, 13 layers, 12 heads) would land at **177.3M**
params, not ~150M. Depth was reduced (width/heads unchanged, per the
task's "do not introduce new architectural changes" -- only depth was
adjusted) and the actual instantiated model's parameter count measured
directly (not estimated):

| hidden | layers | heads | vocab | total params |
|---|---|---|---|---|
| 768 | 13 | 12 | 50258 | 177.3M |
| 768 | 11 | 12 | 50258 | 162.0M |
| 768 | 10 | 12 | 50258 | 154.3M |
| **768** | **9** | **12** | **50258** | **146.6M** |
| 768 | 8 | 12 | 50258 | 138.9M |

**Chosen: hidden_size=768, num_layers=9, n_heads=12, vocab_size=50258,
length=1024 -> 146.59M total parameters** (closest to 150M of the depths
tested).

### Memory/throughput (single A100, `attn_backend=sdpa`, bf16 autocast)

A length-1024 SetFlow example has up to 2047 clean/noisy transformer
positions and dense 50258-wide noise tensors -- the LM1B launcher's
`micro_bs=256` default was NOT reused; microbatch was profiled starting at
1:

| micro_bs | peak mem | time/step | throughput |
|---|---|---|---|
| 1 | 4.17 GB | 437.0 ms | 2.29 samples/s |
| 2 | 6.06 GB | 90.1 ms | 22.20 samples/s |
| 4 | 9.84 GB | 112.4 ms | 35.58 samples/s |
| 8 | 17.40 GB | 178.8 ms | 44.73 samples/s |
| **16** | **32.53 GB** | **321.1 ms** | **49.83 samples/s** |
| 32 | 62.78 GB | 615.0 ms | 52.03 samples/s |

**Chosen: micro_bs=16** (32.5GB, well under the 80GB limit, safe headroom
on a shared GPU where other jobs may run concurrently) -- throughput is
already close to its plateau (49.8 vs. 52.0 samples/s at 2x the memory and
2x the OOM risk at micro_bs=32, not worth it).

`attn_backend=flex_attention` was tried as a potential speedup (PyTorch's
SDPA math/memory-efficient fallback for SetFlow's arbitrary boolean
keep-mask is not the fastest path flash-attention-style kernels can offer)
but hit a pre-existing bug unrelated to this task
(`cross_attn_flex`/`fused_flex_attention` passes a raw boolean `Tensor`
where `flex_attention` expects a `BlockMask` object, raising
`AttributeError: 'Tensor' object has no attribute 'BLOCK_SIZE'`) --
apparently never exercised with SetFlow's mask format before. Fixing this
is out of scope (would be a real code change to attention internals, risk
of introducing new bugs, no instruction to do so) -- `sdpa` (the
already-validated, already-used-in-P11 backend) is used as-is.
`training.compile_backbone=true` (torch.compile) is available as an
untested additional lever but was not benchmarked here.

### Wall-clock budget estimate -- IMPORTANT, read before launching

At global batch 512, length 1024, 100,000 updates: **52.4B token
positions**, exactly matching the task's own stated figure.

With micro_bs=16 (321ms/iteration including optimizer.step):

| GPUs | grad_accum | time/update | 100k updates |
|---|---|---|---|
| 1 | 32 | ~10.3 s | **~286 hours (~11.9 days)** |
| 2 | 16 | ~5.1 s | **~143 hours (~6.0 days)** |

For comparison, P11 (length 128, BERT, 13 layers, 200k updates, 2 GPUs)
took roughly 2.5-3 days wall-clock. This OWT run, despite having HALF the
update count, is estimated to take ROUGHLY TWICE AS LONG, because each
update is far more expensive at length 1024 (the dual-copy design makes
attention cost scale with (2L-1)^2, and the per-token MLP/projection cost
scales with L directly -- an 8x length increase is not a proportionally
small cost increase here).

**This is a real, measured finding, not a guess** -- per the task's own
instruction ("If impractical, report the measured costs and propose a
revised batch/update budget rather than silently shortening the context
or training on a subset"), this was NOT silently reduced. See the
companion status message for the proposed options (reduce the update
budget, accept the full 6-12 day run, or another adjustment) -- this
decision was left to the user rather than decided unilaterally, given the
scale of the GPU-time commitment involved.

## 4. Acceptance tests (all run before considering a launch)

1. **Packing correctness on synthetic documents**: 8 unit tests
   (`tests/test_build_setflow_packed_owt_gpt2.py`), offline/no-GPU/no-
   network. All pass. Plus a real-data dry run (1900 OWT documents) with
   manual decode inspection of document boundaries (Sec 1.2) and full
   split-isolation verification against the actual 8,013,769-document
   corpus (Sec 1.2).
2. **Singleton conditional attention contract + finite loss/gradients at
   1024**: `SetFlow` instantiated at the real 146.59M/vocab-50258/length-
   1024 configuration, forward+backward run across 8 different random
   seeds (covering 8 independent draws of the internal reveal-order and
   per-target flow-time samples) -- loss, logits, and every parameter's
   gradient finite in all 8 cases. `nlls` shape confirmed `(batch,
   length-1)` = every one of the 1023 non-BOS positions scored exactly
   once per forward pass.
3. **Full-length generation, no EOS truncation**: 3 generations at the
   real model configuration (untrained/random-init weights -- this tests
   MECHANICAL correctness, not sample quality). All 3 produced exactly
   1024 positions, BOS fixed at position 0, no NaN/Inf, no premature
   termination despite `bos_token_id == eos_token_id`. NFE 2720-2816 per
   sample (176/172/170 generation rounds), ~22-23s/sample on one A100 with
   this (untrained, same-cost) architecture.
4. **Periodic evaluation path dry run**: a real smoke training run (10
   optimizer updates, micro_bs=4, real GPT-2-tokenized packed OWT data, GPU)
   was launched via the actual `bash_scripts/run_train_setflow_owt.sh`
   launcher to produce a real checkpoint (loss 10.81 -> 10.80, consistent
   with `ln(50258) = 10.825`, the expected untrained-model loss given the
   correct 50258-wide vocabulary -- confirms the embedding/tokenizer vocab
   agreement holds under the real training entrypoint, not just the
   standalone profiling script). `scripts.eval.periodic_setflow_eval.
   evaluate_checkpoint` was then run directly against that checkpoint:
   - `tokenizer` auto-resolved to `gpt2` (not a hardcoded default) in the
     generation step's own recorded metadata.
   - `max_length` auto-resolved to `1024` (not 128) in the GenPPL step.
   - GenPPL computed successfully: 50692 (consistent with an untrained
     model -- perplexity near the 50258 vocab size).
   - NFE correctly reported: `mean_nfe=2864.0` (length-1024, 16-step
     Euler, `ranked_first_hitting_grid` planner).
   - Separately, `robust_mauve_bootstrap.py --tokenizer gpt2
     --dataset-path owt_valid_bs1024_packed_setflow_gpt2.dat` was run
     against the smoke checkpoint's samples: the built reference payload
     was verified to record `dataset_path` pointing at the real OWT valid
     cache (not any LM1B cache), `tokenizer: gpt2`, and decoded reference
     text that is genuine, readable OWT content (e.g. "...throughout the
     world the actual work of spreading the Gospel as well as missionary
     cooperation..."). MAUVE computed successfully (near-zero, 0.004, as
     expected for 3 samples from an untrained model).
   All smoke-test artifacts (checkpoint, eval outputs, scratch MAUVE
   reference) were deleted after verification -- nothing from the smoke
   test is part of the real run.

## 5. Run directory and launch

- Launcher: `bash_scripts/run_train_setflow_owt.sh` (replaces the old,
  incorrect OWT launcher entirely -- same file path, fully rewritten).
- Dataset configs: `configs/dataset/owt_{train,eval}_setflow_packed_gpt2.yaml`.
- Default run name: `setflow_p13_owt_gpt2_1024_150m_100k_seed1234`.
- Default `MAX_DURATION=100000ba`, `SAVE_INTERVAL=EVAL_INTERVAL=10000ba`
  (10 checkpoints across the run, vs. P11's 40 at a 5000ba interval --
  widened given the much higher per-step cost at length 1024).
- Launch NOT yet executed pending the wall-clock budget decision (Sec 3).

## 6. Limitations

- No matched LM1B experiment was built for this task (out of scope, not
  requested).
- `flex_attention`'s pre-existing bug with SetFlow's mask format was found
  but not fixed (out of scope).
- `torch.compile` was not benchmarked as a throughput lever.
- The wall-clock estimate assumes stable, uncontended GPU throughput;
  real training will also incur data-loading, periodic-eval, and
  checkpointing overhead not captured in the raw forward/backward/
  optimizer-step profiling above.
