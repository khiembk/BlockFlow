"""P14a: canonical deterministic seed derivation, shared verbatim between
serial (single-process) and pooled (multi-GPU worker) rollout execution in
`scripts/rl/train_grpo_setflow_budget.py`.

The PREVIOUS scheme (`seed_base = step * 100_000 + H * 1000`, then
`gen_seed = seed_base + g*7 + 1`) had two real gaps:

  1. It never included the run's own `cfg.seed` -- two different training
     runs resumed/launched with different `--seed` but landing on the same
     `global_step`/`H` would deterministically replay IDENTICAL rollouts,
     silently defeating the point of a configurable run seed.
  2. It never included a `group_index` -- when `groups_per_update > 1`, two
     groups sampling the SAME `H` by chance within one update would collide
     on `seed_base` and replay IDENTICAL episodes for both groups.

`derive_seed` is a pure function of every factor the spec requires (run
seed, global update, group index, H, member index, stream), hashed via
`hashlib.sha256` (not Python's randomized `hash()`, which is salted per
process/run and would NOT reproduce identically across the serial
single-process path and pooled worker subprocesses, or across resumed
runs). Both execution paths in `train_grpo_setflow_budget.py` call this
exact function to pre-compute every member's `(gen_seed, mask_seed)` pair
BEFORE branching into the serial-vs-pooled dispatch, so there is only ever
one seed-derivation call site, not two independently-written formulas that
could drift out of sync.
"""
import hashlib

_STREAM_IDS = {"generator": 0, "mask": 1}


def derive_seed(run_seed: int, global_update: int, group_index: int, H: int, member_index: int, stream: str) -> int:
    if stream not in _STREAM_IDS:
        raise ValueError(f"Unknown stream {stream!r}, expected one of {sorted(_STREAM_IDS)}")
    key = (int(run_seed), int(global_update), int(group_index), int(H), int(member_index), _STREAM_IDS[stream])
    digest = hashlib.sha256(repr(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def derive_group_seeds(run_seed: int, global_update: int, group_index: int, H: int, group_size: int) -> list:
    """Returns `[(gen_seed, mask_seed), ...]` for every member of one group,
    all members sharing the same `(run_seed, global_update, group_index, H)`
    and differing only by `member_index`/`stream` -- the single source of
    truth both the serial and pooled execution paths pull from."""
    return [
        (
            derive_seed(run_seed, global_update, group_index, H, member_index, "generator"),
            derive_seed(run_seed, global_update, group_index, H, member_index, "mask"),
        )
        for member_index in range(group_size)
    ]
