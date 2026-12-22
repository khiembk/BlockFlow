"""P14a mandatory tests: deterministic seed derivation shared between serial
and pooled rollout execution. Covers duplicate-budget groups (two groups in
the same update sampling the same H must not collide) and resume
reproducibility (same run seed + global step + group + H + member always
gives the same seeds, regardless of when/where computed)."""
from src.rl.seeding import derive_group_seeds, derive_seed


class TestDeriveSeedDeterminism:
    def test_same_inputs_give_same_seed(self):
        a = derive_seed(1234, 5, 0, 16, 2, "generator")
        b = derive_seed(1234, 5, 0, 16, 2, "generator")
        assert a == b

    def test_different_run_seed_gives_different_seed(self):
        a = derive_seed(1234, 5, 0, 16, 2, "generator")
        b = derive_seed(5678, 5, 0, 16, 2, "generator")
        assert a != b

    def test_generator_and_mask_streams_differ(self):
        gen = derive_seed(1234, 5, 0, 16, 2, "generator")
        mask = derive_seed(1234, 5, 0, 16, 2, "mask")
        assert gen != mask

    def test_different_group_index_gives_different_seed_even_with_same_H(self):
        # The exact bug this fixes: two groups in the same update sampling
        # the same H must not collide.
        a = derive_seed(1234, 5, group_index=0, H=16, member_index=0, stream="generator")
        b = derive_seed(1234, 5, group_index=1, H=16, member_index=0, stream="generator")
        assert a != b

    def test_different_member_index_gives_different_seed(self):
        a = derive_seed(1234, 5, 0, 16, member_index=0, stream="generator")
        b = derive_seed(1234, 5, 0, 16, member_index=1, stream="generator")
        assert a != b

    def test_different_global_update_gives_different_seed(self):
        a = derive_seed(1234, 5, 0, 16, 0, "generator")
        b = derive_seed(1234, 6, 0, 16, 0, "generator")
        assert a != b

    def test_unknown_stream_rejected(self):
        try:
            derive_seed(1234, 5, 0, 16, 0, "bogus")
            assert False, "expected ValueError"
        except ValueError:
            pass


class TestDeriveGroupSeeds:
    def test_all_members_share_h_but_get_distinct_seed_pairs(self):
        pairs = derive_group_seeds(1234, 10, 0, H=32, group_size=4)
        assert len(pairs) == 4
        gen_seeds = [p[0] for p in pairs]
        mask_seeds = [p[1] for p in pairs]
        assert len(set(gen_seeds)) == 4  # all distinct
        assert len(set(mask_seeds)) == 4
        assert set(gen_seeds).isdisjoint(set(mask_seeds))  # generator/mask streams never collide

    def test_duplicate_budget_groups_in_same_update_do_not_collide(self):
        # Two groups in ONE update both happen to sample H=16 -- exactly
        # the scenario the old seed_base formula (step*100_000 + H*1000,
        # with no group_index) would have collided on.
        group_0 = derive_group_seeds(1234, 7, group_index=0, H=16, group_size=4)
        group_1 = derive_group_seeds(1234, 7, group_index=1, H=16, group_size=4)
        assert group_0 != group_1
        flat_0 = {s for pair in group_0 for s in pair}
        flat_1 = {s for pair in group_1 for s in pair}
        assert flat_0.isdisjoint(flat_1)

    def test_resume_reproducibility(self):
        # "Resuming" just means re-deriving the seeds for the same
        # (run_seed, global_update, group_index, H) -- must give identical
        # results regardless of whether this is the original run or a
        # resumed continuation computing the same step over again.
        original = derive_group_seeds(1234, 50, 0, H=64, group_size=4)
        resumed = derive_group_seeds(1234, 50, 0, H=64, group_size=4)
        assert original == resumed

    def test_different_run_seed_gives_fully_different_group(self):
        a = derive_group_seeds(1234, 50, 0, H=64, group_size=4)
        b = derive_group_seeds(9999, 50, 0, H=64, group_size=4)
        assert a != b
