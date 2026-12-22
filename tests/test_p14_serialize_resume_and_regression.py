"""P14 mandatory unit tests (spec section 8, remaining items): serialize/
resume determinism for a tiny policy+optimizer+RNG state; absolute-position/
reveal-order/BOS-exclusion/no-EOS-early-stop decode-output properties; and
confirmation that the existing WMT14 RL path (`src/rl/policy.py`,
`src/rl/grpo.py`, `tests/test_grpo_policy.py`) is completely untouched by
this P14 module set.
"""
import subprocess
import sys

import torch

from src.rl.budget_grpo import BudgetGroupSample, budget_grpo_update
from src.rl.budget_mask_policy import BudgetMaskPolicy
from src.rl.setflow_rollout import run_budget_episode
from src.rl.budget_mask_policy import nonempty_bernoulli_sample
from tests._tiny_setflow import make_tiny_setflow

NUM_FLOW_STEPS = 4
EMBED_DIM = 8


def _random_action_fn(scalars, token_embeds, b, H, rng):
    n = scalars.shape[0]
    logits = torch.randn(n, generator=rng) if rng is not None else torch.randn(n)
    return nonempty_bernoulli_sample(logits, generator=rng)


class TestSerializeResumeDeterminism:
    def test_policy_optimizer_rng_state_round_trips(self, tmp_path):
        torch.manual_seed(0)
        policy = BudgetMaskPolicy(token_embed_dim=EMBED_DIM, hidden_dim=16)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

        model = make_tiny_setflow(seed=20)
        traces = []
        for g in range(4):
            def action_fn(scalars, token_embeds, b, H, rng, _policy=policy):
                return _policy.sample_action(scalars, token_embeds, b, H, rng)

            traces.append(
                run_budget_episode(
                    model, budget_B=NUM_FLOW_STEPS * 4, action_fn=action_fn,
                    num_flow_steps=NUM_FLOW_STEPS, device="cpu",
                    generator_seed=500 + g, mask_seed=600 + g,
                )
            )
        group = [BudgetGroupSample(episode=t, reward=float(i) * 2.0) for i, t in enumerate(traces)]
        budget_grpo_update(policy, optimizer, [group])

        ckpt_path = tmp_path / "policy_step1.pt"
        global_step = 1
        rng_state = torch.get_rng_state()
        torch.save(
            {
                "policy_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "rng_state": rng_state,
                "generator_checkpoint_sha256": "deadbeef",
                "generator_config_identity": {"batch": 130000, "vocab_size": 30522},
            },
            ckpt_path,
        )

        policy_b = BudgetMaskPolicy(token_embed_dim=EMBED_DIM, hidden_dim=16)
        optimizer_b = torch.optim.Adam(policy_b.parameters(), lr=1e-3)
        payload = torch.load(ckpt_path, weights_only=False)
        policy_b.load_state_dict(payload["policy_state_dict"])
        optimizer_b.load_state_dict(payload["optimizer_state_dict"])
        torch.set_rng_state(payload["rng_state"])

        for p_a, p_b in zip(policy.parameters(), policy_b.parameters()):
            assert torch.equal(p_a, p_b)
        assert payload["global_step"] == 1
        assert payload["generator_checkpoint_sha256"] == "deadbeef"

        # Reproducible rollout from the resumed state: a fresh model instance
        # plus the resumed policy, fed the same seeds, must reproduce the
        # exact same mask decisions as a from-scratch run with the same
        # fresh policy weights.
        model_c = make_tiny_setflow(seed=20)

        def action_fn_b(scalars, token_embeds, b, H, rng, _policy=policy_b):
            return _policy.sample_action(scalars, token_embeds, b, H, rng)

        trace_resumed = run_budget_episode(
            model_c, budget_B=NUM_FLOW_STEPS * 4, action_fn=action_fn_b,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=777, mask_seed=888,
        )

        model_d = make_tiny_setflow(seed=20)

        def action_fn_a(scalars, token_embeds, b, H, rng, _policy=policy):
            return _policy.sample_action(scalars, token_embeds, b, H, rng)

        trace_fresh = run_budget_episode(
            model_d, budget_B=NUM_FLOW_STEPS * 4, action_fn=action_fn_a,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=777, mask_seed=888,
        )
        assert trace_resumed.raw_full_ids == trace_fresh.raw_full_ids
        assert [r.mask.tolist() for r in trace_resumed.rounds] == [r.mask.tolist() for r in trace_fresh.rounds]


class TestDecodeConventions:
    def test_bos_excluded_and_absolute_positions_cover_full_canvas_no_early_stop(self):
        model = make_tiny_setflow(seed=21)
        trace = run_budget_episode(
            model, budget_B=NUM_FLOW_STEPS * 5, action_fn=_random_action_fn,
            num_flow_steps=NUM_FLOW_STEPS, device="cpu", generator_seed=1, mask_seed=2,
            decode_fn=lambda ids: " ".join(str(i) for i in ids),
        )
        # decode_fn receives raw_full_ids[1:] -- BOS (position 0) excluded.
        decoded_ids = [int(x) for x in trace.decoded_text.split()]
        assert len(decoded_ids) == len(trace.raw_full_ids) - 1
        assert decoded_ids == trace.raw_full_ids[1:]
        # EOS is an ordinary token in packed data -- generation always runs
        # until every canvas position is committed, regardless of content.
        assert len(trace.raw_full_ids) == model.length
        assert sorted(trace.reveal_order) == list(range(model.length))


class TestWmt14PathUntouched:
    def test_existing_wmt14_grpo_tests_still_pass(self):
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_grpo_policy.py", "-q"],
            cwd="/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2",
            capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
