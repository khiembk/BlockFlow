# Why more Euler steps makes `uniform_physical` worse (not better)

Short version: `uniform_physical` places Euler integration steps uniformly
in raw physical interpolation time `t`. The alpha(t, vocab_size) curve this
model's vocab size induces is so steep near `t~0.9` that it saturates to
`tau=1.0` almost immediately and then stays pinned there for the rest of
the `[t, 1]` range. At 16 steps, only the single *last* step lands in that
saturated region. At 32 steps, *three* consecutive steps do -- each one
conditioning the network on "you're done, this is basically the clean
target" when `z` has not actually converged yet. That mismatch (never seen
in training) gets paid three times instead of once, and the resulting bad
Euler updates compound right before the final commit, which is exactly
where damage matters most.

## 1. The results that prompted this

### ba60000, 16 vs 32 steps

| steps | schedule | GenPPL | entropy (ratio) | MAUVE |
|---|---|---|---|---|
| 16 | flm_decoding_error (old default) | 142.81 | 4.3234 (0.8910) | 0.8616 +/- 0.0526 |
| 16 | **uniform_physical** | **104.45** | 4.2890 (0.8840) | **0.9056 +/- 0.0740** |
| 32 | flm_decoding_error | 141.03 | 4.3216 (0.8907) | **0.8140 +/- 0.1044** |
| 32 | uniform_physical | **136.76** | 4.2977 (0.8858) | 0.6363 +/- 0.1427 |

At 32 steps, `uniform_physical` still edges out GenPPL slightly but its
MAUVE collapses (0.636 vs 0.814) -- the first sign something breaks at
higher step counts.

### ba120000, 16 vs 32 steps (sharper regression)

| steps | schedule | GenPPL | entropy (ratio) | MAUVE |
|---|---|---|---|---|
| 16 | **uniform_physical** (current default) | **102.88** | 4.2656 (0.8791) | **0.9332 +/- 0.0489** |
| 32 | uniform_physical | **166.12** | 4.2805 (0.8822) | **0.4755 +/- 0.1340** |
| 32 | flm_decoding_error | *(run in progress -- not complete as of this writing)* | -- | -- |

At ba120000 (a much better-trained checkpoint than ba60000), the 32-step
regression is far sharper: GenPPL goes from the best-of-run 102.88 all the
way up to 166.12 (worse than this checkpoint's own 16-step default AND
worse than the old schedule's entire 95k-115k plateau), and MAUVE falls to
0.476 -- the worst MAUVE recorded for `uniform_physical` anywhere in this
run.

## 2. The mechanism, with actual numbers

`SetFlow._solve_candidates` (`src/denoiser/setflow.py`) builds, for
`uniform_physical`:

```python
t_grid = torch.linspace(0, 1, num_flow_steps + 1)   # uniform in RAW time
u_grid = self._time_reparam.t_to_tau(t_grid)        # tau = alpha(t, V)
```

`u_grid[n]` is what the network is actually told (`network_time`) at step
`n`; only indices `0..num_flow_steps-1` are ever used as conditioning (the
loop returns `q` directly on the last iteration instead of computing a
further step). Querying `TimeReparam.t_to_tau` for this model's vocab size
(30522) at the uniform-time grid points:

```
N=16 (good):
  step 13: t=0.8125 -> tau=0.583
  step 14: t=0.8750 -> tau=0.997
  step 15: t=0.9375 -> tau=1.000      <- only ONE step pinned at tau=1.0

N=32 (bad):
  step 28: t=0.8750 -> tau=0.997
  step 29: t=0.9063 -> tau=1.000      <- pinned
  step 30: t=0.9375 -> tau=1.000      <- pinned (redundant)
  step 31: t=0.9688 -> tau=1.000      <- pinned (redundant)
```

(Both N=16 and N=32 spend the *same fraction* -- 75% -- of their steps
below tau=0.1, since that's a property of the physical-time range, not the
step count. That part scales harmlessly. The problem is specifically the
saturated tail.)

`tau=1.0` is supposed to mean "`z` is (approximately) the exact one-hot
clean target" -- that is what the model was trained to expect whenever it's
told `tau=1`. But during generation, `z` at steps 29/30/31 is still the
*Euler-blended, not-yet-converged* intermediate state from the previous
updates -- it is not actually clean. Telling the network "you're at
`tau=1`, treat this as resolved" when the input is not resolved is a
conditioning regime the model never saw in training. At 16 steps this
mismatch happens once (unavoidable, since the very last query must always
claim `tau` near 1 to commit an answer). At 32 steps it happens three times
in a row, and each of those produces an Euler update computed from a
confused/degenerate prediction `q` -- compounding drift into `z` in the
last few, most consequential steps, right before the final commit.

This is different from (and sharper than) the more generic "early steps
waste budget in the low-signal region" intuition from `time_reparam.py`'s
own docstring -- that applies identically to 16 and 32 steps (same 75%
fraction) and doesn't by itself explain why 32 is *worse* than 16. The
repeated-saturation effect is specific to increasing `num_flow_steps` under
a FIXED, step-count-independent grid like `uniform_physical`'s
`linspace(0, 1, N+1)`: more steps don't spread out to track where the
alpha curve actually has signal, they just revisit the already-saturated
tail more times.

`flm_decoding_error`, by contrast, places steps uniformly in `tau` by
construction, so by definition it can never produce more than one step at
exactly `tau=1.0` regardless of `num_flow_steps` -- which is presumably why
it doesn't show this same sharp regression at 32 steps (see the ba60000
table above, where its MAUVE actually *improves* slightly going from 16 to
32 steps: 0.8616 -> 0.8140... note: actually a slight *decrease* there too,
worth a closer look, but nowhere near `uniform_physical`'s collapse).

## 3. Open questions / what to check next

- Is the fix as simple as clipping the uniform-time grid so it never
  queries `t` values whose `tau` is already within some epsilon of 1.0 for
  more than one step (effectively a hybrid: uniform-in-t until saturation,
  then one final commit step)?
- Does the regression scale further at 64 steps (even more redundant
  saturated-tail queries)?
- Is MAUVE's wide bootstrap std at 32 steps (e.g. 0.1340 sample_std at
  ba120000) itself a symptom -- i.e. some generations are fine and others
  are badly corrupted by the repeated-saturation effect, producing high
  variance rather than a uniformly-bad distribution?
