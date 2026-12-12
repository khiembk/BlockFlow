# Plain shared-linear, full 8k->24k run: final results

Continuation of `docs/blockflow_p5_normalization_comparison_results.md` --
the plain (unnormalized) `shared_linear` arm, resumed in two further stages
(8k->16k, then 16k->24k, both confirmed genuine resumes from the real
checkpoints, not restarts) to the full 24k budget. Same seed=1, data order,
`global_batch_size=544`, `lr=3e-4`, `flow_scope=next_block_only`,
`active_attention=isolated_blocks`, `commit_size=16`,
`gaussian_logit_residual=false` throughout -- identical to P3's MLP arm
except the embedding type.

## Held-out eval perplexity trajectory

| step | held-out eval perplexity |
|---|---|
| 16000 | 183.7 |
| 24000 | **56.8** |

## Generation eval (N=100, same protocol as P3/P4)

| metric | P3 MLP, 24k | Arm C plain shared-linear, 24k |
|---|---|---|
| entropy@commit (nats) | 6.07 | **5.60** |
| gen_ppl | 3452 | **2732** |
| MAUVE (N=100, screening only) | **0.0186** | 0.0077 |

## Matched time-bin accuracy, 24k checkpoints (32 real LM1B sequences)

| tau | shared-linear 24k acc | MLP 24k acc |
|---|---|---|
| 0.1 | **0.364** | 0.353 |
| 0.3 | **0.438** | 0.422 |
| 0.5 | **0.463** | 0.449 |
| 0.7 | **0.480** | 0.466 |
| 0.9 | **0.499** | 0.483 |

`sanity_channel_matches_across_models=True` -- confirmed identical `z_tau`
across both models, not independently redrawn noise.

## Interpretation

Plain shared-linear is now ahead of the MLP baseline on time-bin accuracy
at every tau bin tested, and ahead on gen_ppl and entropy (lower/more
confident). MAUVE at N=100 is the one metric where it's behind MLP's
24k number -- per this session's own standing rule, N=100 MAUVE is a noisy
screening signal, not a reliable ranking statistic, so this single metric
is not treated as overriding the more consistent accuracy/gen_ppl/entropy
picture. Both models have fewer parameters than the original 135M LM1B
run, but are parameter-matched to each other in the 24-32M range except for
the known confound (shared-linear ~23.7M vs. MLP ~31.54M from removing the
input MLP).

Taken together with `docs/blockflow_normalization_failure_audit.md`'s
finding that the normalized variant is clearly worse: **plain shared-linear
at 24k is a modest but real net positive over the MLP baseline on this run**,
not merely "caught up." No further training was launched as part of
producing this result -- this is the already-approved 24k continuation
completing.
