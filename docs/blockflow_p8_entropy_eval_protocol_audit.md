# P8: repairing the entropy evaluation protocol (not the formula)

Checkpoint: `ep2-ba120000-rank0.pt` (120,000-step, ~23.7M-param, shared-linear
embedding, Gaussian residual OFF, greedy decoding, matched seed/architecture
across both modes below). No retraining, no formula change, no flow-path
change in this audit.

## Code changes

- `src/denoiser/blockflow.py::generate` gains a `stop_on_eos: bool = True`
  parameter. Default preserves the existing EOS-triggered early-stopping
  behavior byte-for-byte (confirmed: 30/30 existing `test_blockflow*.py`
  tests still pass). `stop_on_eos=False` skips that trimming entirely, so
  the commit loop runs until the full `max_new_tokens` budget is filled
  regardless of EOS appearing mid-generation -- no padding or forced
  replacement needed, since the loop naturally keeps committing blocks.
- `scripts/eval/token_diversity.py` (new, pure Python, no torch/transformers
  import): `shannon_entropy_from_ids`, `log_length_ceiling`,
  `entropy_deficit`, `repeated_ngram_fraction`, `token_diversity_diagnostics`
  -- the four-token-view diagnostic the audit specified. 22 standard-library
  tests in `tests/test_token_diversity.py`, runnable via
  `python -m unittest discover -s tests -p test_token_diversity.py` with no
  GPU/conda environment.
- `scripts/eval/generate_samples_blockflow.py`: new `--fixed-length` CLI
  flag (default off, preserves "native" behavior exactly); `generate_samples`
  now also returns a `diagnostics` dict (written to
  `metadata["token_diversity_diagnostics"]`) covering attempted count, empty
  decoded count, early-EOS-stop count, EOS-anywhere-in-continuation count,
  target-length completion fraction, special-id fraction, and per-view
  mean length/entropy/deficit. Existing `generated_text_entropy`/`seq_rep_4`
  functions are UNCHANGED (kept for historical comparability, per the
  audit's own instruction not to change the formula).
- Two historical one-off scripts (`run_p4_0a_residual_sweep.py`,
  `run_p5_1_sampling_sensitivity.py`) updated to unpack the new 5-tuple
  return from `generate_samples` (discarding the new diagnostics field) --
  no behavior change, just kept from bitrotting.

Full suite: 194 passed (up from 168), same 6 pre-existing unrelated
failures (expired HF OAuth token, confirmed unrelated in multiple prior
phases this session).

## Phase A: paired native vs. fixed-length diagnostics (real run, N=100 each)

Both runs: same checkpoint, same seed (`--base-seed 1234`), greedy decoding,
`commit_size=16`, 16 Euler steps, `flow_scope=next_block_only`.

| metric | native (default EOS stopping) | fixed128 (`stop_on_eos=False`) |
|---|---|---|
| num_attempted | 100 | 100 |
| num_empty_decoded | 0 | 0 |
| num_early_eos_stops | 100 (all stopped before 127 tokens) | 0 |
| num_eos_anywhere_in_continuation | -- (stopping makes this moot) | **100/100** |
| target_length_completion_fraction | n/a (native mode by design) | **1.0** (every attempt exactly 128 tokens) |
| mean length (decoded/re-tokenized view) | 31.26 tokens | 121.77 tokens |
| mean entropy, decoded/re-tokenized (nats) | 3.0622 | 3.9470 |
| mean log-length ceiling (nats) | 3.2752 | 4.8520 (=log(128)) |
| mean entropy/ceiling ratio | **0.94** | **0.81** |
| mean special-id fraction in continuation | n/a | 3.9% |
| repeated unigram fraction | 0.1300 | **0.4080** |
| repeated bigram fraction | 0.00898 | **0.1136** |
| repeated 4-gram fraction (seq-rep-4) | 0.0000 | **0.0213** |
| gen_ppl (gpt2-large, existing protocol) | 575.3 | **288.7** |

Confirms the audit's own independent re-tokenization numbers exactly
(native entropy 3.0622183 vs. their reported 3.06221831; length 31.26 vs.
their 31.26).

## Interpretation (per the audit's own decision framework)

- **Native raw IDs stop early, 100% of the time, well before the 127-token
  budget** -- confirms the EOS stopping mechanism is actually firing, not a
  red herring.
- **Forcing the full budget (fixed128) raises absolute entropy (3.06 ->
  3.95) but LOWERS the entropy/ceiling ratio (0.94 -> 0.81) and
  substantially raises every repetition metric** (unigram 13%->41%, bigram
  0.9%->11.4%, 4-gram 0%->2.1%). This is the audit's own flagged failure
  mode: **"fixed-length entropy low even on raw IDs indicates insufficient
  within-sequence diversity, not just early stopping."** The low native
  entropy is NOT purely a length artifact that resolves favorably when
  removed -- continuing past the natural stopping point reveals genuinely
  worse within-sequence diversity, not hidden diversity that early stopping
  was suppressing.
- **EOS appears somewhere in the continuation of 100/100 fixed-length
  samples**, even though generation doesn't stop there. The model
  consistently "wants" to stop around the same point regardless of whether
  it's allowed to.
- **gen_ppl paradoxically IMPROVES at fixed length (575 -> 289)** despite
  the entropy/repetition picture getting worse. This is exactly the trap
  the audit's own interpretation section warns about: "good entropy does
  not prove corpus coverage or fluency" -- the converse also holds here:
  repetitive, predictable continuations are inherently easier for an
  external LM to assign low perplexity to. Lower gen_ppl here reflects
  predictability, not quality. **Do not read the gen_ppl improvement as
  evidence fixed-length generation is "better."**

## Phase B: data audit (read-only, no retraining)

Inspected `/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/lm1b_train_bs128_unwrapped.dat`
directly (50-row sample, real `attention_mask`, not inferred from decoded
text):

| | value |
|---|---|
| tensor width | 128 |
| mean valid length (`attention_mask` sum) | **27.5** tokens |
| min / max valid length | 5 / 71 tokens |
| mean `[PAD]` token count per row | **100.5** tokens |

Decoded example (with specials): `[CLS] while athletes in different
professions dealt with doping scandals and other controversies, woods
continued to do what he did best : dominate the field of professional golf
and rake in endorsements. [SEP] [PAD] [PAD] [PAD] ...` (real content ends
at token ~35, then [PAD] fills the remaining ~93 positions).

**Confirmed: the training data is genuinely "unwrapped" -- one sentence per
128-length row, heavily padded, NOT packed multi-sentence 128-token chunks
per the FLM recipe** (`lm1b-wrap`, BERT uncased, inter-sentence EOS
delimiters, no padding). This is not inferred from filenames or decoded
text alone, per the audit's own standard -- it's measured directly from the
real `attention_mask` tensors.

This single fact explains both halves of Phase A's result: the model's
mean native generation length (31.26) closely matches the training data's
own mean valid length (27.5) -- the model learned exactly the length
distribution it was shown. Forcing it past that point (fixed128) is
genuinely out-of-distribution, which is why repetition increases there
rather than revealing untapped fluency.

## What was NOT done (explicitly gated, per the audit's own instructions)

- No packed-data preparation was started.
- No new training run (small controlled packed model or otherwise) was
  started.
- No claim is made about what GenPPL/entropy a packed-data model would
  achieve -- the audit explicitly warns "continuing past EOS on the
  unwrapped model can be out-of-distribution" and "do not claim the
  fixed-length score beforehand."

## Recommendation

The checkpoint's low entropy is **not primarily an evaluation-length
artifact** -- it is consistent with (and well explained by) training on
unwrapped, single-sentence, heavily-padded data, which the model has
learned faithfully. The entropy ceiling math (`H <= log(L)`) and the
measured native-mode ratio (0.94) show the model is already close to
maximally diverse for the sequence lengths it was actually trained on;
the problem is that those lengths (mean 27.5 valid tokens) are themselves
far short of the 128-token packed-sequence target FLM's own recipe uses
(and that this project's held-out LM1B human-text reference of ~4.3 nats
implicitly assumes).

**Single next action, not yet started, pending explicit approval:**
prepare a small, matched-architecture packed-LM1B control run (same
~23.7M-param config, same objective, same optimizer/schedule shape) to
test whether packed training data closes the entropy/length gap, per
Phase B's own stated plan -- keeping the existing unwrapped-trained model
as a separate, preserved control rather than retraining over it.
