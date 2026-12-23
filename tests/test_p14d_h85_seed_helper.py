"""P14d section 3: `_resolve_validation_base_seed` must preserve the exact
legacy H32/H64 seed ranges unchanged, and deterministically derive a
disjoint, collision-free base seed for any other H (e.g. H=85) instead of
raising `KeyError` via the old bare dict indexing."""
import importlib.util

import pytest

spec = importlib.util.spec_from_file_location("tgsb", "scripts/rl/train_grpo_setflow_budget.py")
tgsb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tgsb)


@pytest.mark.parametrize("H,expected", [(32, 900_000), (64, 950_000)])
def test_legacy_small_seeds_unchanged(H, expected):
    assert tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_SMALL_BASE_SEED) == expected


@pytest.mark.parametrize("H,expected", [(32, 970_000), (64, 980_000)])
def test_legacy_full_seeds_unchanged(H, expected):
    assert tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_FULL_BASE_SEED) == expected


def test_old_dict_indexing_would_have_raised():
    with pytest.raises(KeyError):
        _ = tgsb.VALIDATION_SMALL_BASE_SEED[85]


@pytest.mark.parametrize("H", [1, 16, 48, 85, 128, 200])
def test_novel_H_resolves_without_error(H):
    small = tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_SMALL_BASE_SEED)
    full = tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_FULL_BASE_SEED)
    assert isinstance(small, int) and isinstance(full, int)


def test_novel_H_is_deterministic_across_calls():
    a = tgsb._resolve_validation_base_seed(85, tgsb.VALIDATION_SMALL_BASE_SEED)
    b = tgsb._resolve_validation_base_seed(85, tgsb.VALIDATION_SMALL_BASE_SEED)
    assert a == b


def test_novel_H_small_and_full_differ():
    small = tgsb._resolve_validation_base_seed(85, tgsb.VALIDATION_SMALL_BASE_SEED)
    full = tgsb._resolve_validation_base_seed(85, tgsb.VALIDATION_FULL_BASE_SEED)
    assert small != full


@pytest.mark.parametrize("H", [1, 16, 48, 85, 128, 200])
def test_novel_H_never_collides_with_legacy_band(H):
    # legacy small band: 900_000..900_031 / 950_000..950_031
    # legacy full band:  970_000..970_149 / 980_000..980_149
    small = tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_SMALL_BASE_SEED)
    full = tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_FULL_BASE_SEED)
    for base in (small, full):
        assert not (900_000 <= base <= 900_031)
        assert not (950_000 <= base <= 950_031)
        assert not (970_000 <= base <= 970_149)
        assert not (980_000 <= base <= 980_149)


def test_different_H_values_get_different_seeds_with_high_probability():
    seeds = {H: tgsb._resolve_validation_base_seed(H, tgsb.VALIDATION_SMALL_BASE_SEED) for H in range(1, 30)}
    assert len(set(seeds.values())) == len(seeds)
