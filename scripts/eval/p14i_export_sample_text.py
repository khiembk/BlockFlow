"""P14i Phase A: export Arm A/B samples to sample_text/, matching the
established P14g/P14h markdown naming and format convention."""
import json

CONFIGS = [
    (
        "outputs/p14i/phase_a/posbias_a_alpha0/posbias_a_alpha0_n1000.json",
        "sample_text/p14i_posbias_a_alpha0_1000samples.md",
        "# P14i Phase A -- position-bias Arm A (alpha=0, corrected calibration), N=1000 generated samples",
        "MLP architecture, `position_bias_enabled=True`, `position_bias_init_alpha=0.0` "
        "(flat prior, new bisection-based per-round calibration replacing the old "
        "`_budget_prior_logit` intercept). Proven byte-identical to the Transformer "
        "architecture via `p14i_posbias_equivalence_check.py` (8/8 seeds for both alphas), "
        "so only MLP was dispatched for production.",
    ),
    (
        "outputs/p14i/phase_a/posbias_b_alpha0.15/posbias_b_alpha0.15_n1000.json",
        "sample_text/p14i_posbias_b_alpha0.15_1000samples.md",
        "# P14i Phase A -- position-bias Arm B (alpha=0.15, selected), N=1000 generated samples",
        "MLP architecture, `position_bias_enabled=True`, `position_bias_init_alpha=0.15` -- "
        "the positive alpha selected by matching the 100k-schedule CPU simulation's mean "
        "committed-position offset against `outputs/p14g/mlp/policy_step600.pt`'s real N=200 "
        "native schedule replay (see `outputs/p14i/phase_a/simulation/alpha_selection.json`). "
        "Same calibration machinery as Arm A, non-zero prior bias toward offsets closer to "
        "the eligible window's minimum.",
    ),
]


def main():
    for path, out_path, title, desc in CONFIGS:
        with open(path) as f:
            d = json.load(f)
        meta = d["metadata"]
        lines = [title, "", desc, "", "## Generation metadata", "```json",
                 json.dumps(meta, indent=2), "```", "", "## All 1000 generated samples", ""]
        for i, s in enumerate(d["samples"], 1):
            lines.append(f"{i}. {s}")
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(out_path, "written,", len(d["samples"]), "samples")


if __name__ == "__main__":
    main()
