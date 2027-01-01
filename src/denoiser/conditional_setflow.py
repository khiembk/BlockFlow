"""Conditional SW-SetFlow. Keep packed LM1B training and its checkpoints separate."""
import torch

from src.denoiser.base import DenoiserInput
from src.denoiser.setflow import SetFlow, SetFlowConfig, _build_time_grid
from src.denoiser.setflow_order import (
    assign_reveal_bins,
    make_setflow_order_schedule,
    plan_ranked_first_hitting_grid,
)


class ConditionalSetFlowConfig(SetFlowConfig):
    def __init__(self, target_capacity=96, **kwargs):
        super().__init__(**kwargs)
        if not 1 <= self.max_window <= target_capacity < self.length:
            raise ValueError("Require max_window <= target_capacity < length")
        if self.training_set_size != 1 or self.order_grid_steps < 1:
            raise ValueError("Use singleton training and a positive grid size")
        self.target_capacity = target_capacity


class ConditionalSetFlow(SetFlow):
    config_class = ConditionalSetFlowConfig

    def __init__(self, config, tokenizer=None, **kwargs):
        super().__init__(config, tokenizer=tokenizer, **kwargs)
        self.capacity = config.target_capacity
        # Fixed horizon independent of source length and ground-truth EOS.
        self.target_schedule = make_setflow_order_schedule(
            self.capacity, self.desired_window, self.max_window
        )

    def _times(self, batch, device):
        return self.target_schedule.compute_first_hitting_times(
            batch_size=batch, length=self.capacity, device=device, dtype=torch.float64
        )

    def _prepare_inputs(self, input_ids, attention_mask=None, context_mask=None,
                        t=None, past_key_values=None):
        if context_mask is None or attention_mask is None:
            raise ValueError("Conditional training requires context and validity masks")
        b, length = input_ids.shape
        m, device = self.capacity, input_ids.device
        s = length - m
        if length != self.length:
            raise ValueError("Collate to model.config.length with right padding")
        pos = torch.arange(length, device=device)
        ns = context_mask.long().sum(1, keepdim=True)
        n = attention_mask.long().sum(1, keepdim=True)
        if not ((ns > 0) & (ns <= s) & (n > ns) & (n - ns <= m)
                & (context_mask.bool() == (pos < ns))
                & (attention_mask.bool() == (pos < n))).all():
            raise ValueError("Expected nonempty source, target and optional right padding")

        # Clean sequence = source slots, then targets sorted by reveal rank.
        # Positions for RoPE remain in original, unpadded semantic coordinates.
        valid = pos[:m] < n - ns
        order = self._times(b, device).masked_fill(~valid, -torch.inf).argsort(
            dim=-1, descending=True, stable=True
        )
        target_pos = ns + order
        src = pos[:s].expand(b, -1)
        perm = torch.cat([src, target_pos], 1)
        clean_valid = torch.cat([src < ns, valid], 1)
        clean = input_ids.gather(1, perm).masked_fill(~clean_valid, self.pad_token_id)
        labels = clean[:, s:]
        tau = torch.rand(b, m, device=device, dtype=torch.float32)
        phys = self._time_reparam.tau_to_t(tau).float()
        z = torch.randn(b, m, self.vocab_size, device=device, dtype=torch.float32)
        z.mul_(1 - phys[..., None]).scatter_add_(-1, labels[..., None], phys[..., None])
        embeds = torch.cat([self.backbone.vocab_embed(clean),
                            z @ self.backbone.vocab_embed.embedding], 1)

        # No noisy query sees its own clean label, future labels or siblings.
        rank = torch.arange(length + m, device=device)
        q, k = rank[:, None], rank[None, :]
        keep = torch.where(q < length, k <= q, (k < q - m) | (k == q))
        keys = torch.cat([clean_valid, valid], 1)
        keep = keep[None, :, :] & keys[:, None, :]
        return DenoiserInput(
            xt=clean, x0=labels, tokens_mask=valid.float(), t=phys,
            attention_mask=self._preprocess_attention_mask(keep[:, None], torch.float32),
            backbone_kwargs=dict(
                inputs_embeds=embeds, position_ids=torch.cat([perm, target_pos], 1),
                network_time=torch.cat([torch.ones_like(clean, dtype=tau.dtype), tau], 1),
                perm=perm,
            ),
        )

    @torch.inference_mode()
    def generate(self, inputs, attention_mask=None, max_new_tokens=None,
                 num_flow_steps=None, planner="ranked_first_hitting_grid",
                 time_schedule="flm_decoding_error", mix_alpha=None,
                 return_dict_in_generate=False, do_sample=False, **kwargs):
        if inputs.ndim != 2 or inputs.size(0) != 1 or do_sample or kwargs:
            raise ValueError("Expected one source and argmax decoding with supported options")
        if attention_mask is not None:
            inputs = inputs[attention_mask.bool()].view(1, -1)
        device, s = inputs.device, inputs.size(1)
        m = self.capacity if max_new_tokens is None else max_new_tokens
        steps = self.num_flow_steps if num_flow_steps is None else num_flow_steps
        if not (0 < s <= self.length - self.capacity and 0 < m <= self.capacity and steps > 0):
            raise ValueError("Check source length, generation capacity and solver steps")
        grid, _ = _build_time_grid(self._time_reparam, time_schedule, steps, device,
                                   mix_alpha=mix_alpha)
        times = self._times(1, device)[0, :m].cpu()
        ranked = times.argsort(descending=True, stable=True).tolist()
        if planner == "singleton_replay":
            groups = [[p] for p in ranked]
        elif planner == "ranked_first_hitting_grid":
            groups = plan_ranked_first_hitting_grid(
                ranked, assign_reveal_bins(times, self.order_grid_steps), self.max_window
            )
        else:
            raise ValueError(f"Unknown planner {planner}")

        canvas = inputs.new_empty((1, s + m))
        canvas[:, :s] = inputs
        known = list(range(s))
        end, rounds = m, 0
        for group in groups:
            # An EOS can arrive before a lower position. Resolve all holes
            # before it, dropping speculative context beyond the earliest EOS.
            candidates = [s + p for p in group if p < end]
            if not candidates:
                continue
            probs = self._solve_candidates(
                canvas[:, known], inputs.new_tensor([known]), inputs.new_tensor([candidates]),
                steps, time_schedule=time_schedule, mix_alpha=mix_alpha,
            )
            ids = probs.argmax(-1)
            canvas[:, candidates] = ids
            rounds += 1
            known.extend(candidates)
            for p, token in zip(candidates, ids[0].tolist()):
                if token == self.eos_token_id:
                    end = min(end, p - s + 1)
            known = [p for p in known if p < s + end]
            if len(known) == s + end:
                break
        sequences = canvas[:, :s + end]
        if return_dict_in_generate:
            from src.denoiser.blockflow import BlockFlowGenerationOutput
            return BlockFlowGenerationOutput(
                sequences=sequences, nfe=rounds * (len(grid) - 1), num_rounds=rounds
            )
        return sequences
