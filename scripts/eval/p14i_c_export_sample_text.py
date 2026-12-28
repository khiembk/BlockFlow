"""P14i Phase C: export Arm C/D samples to sample_text/, matching the
established P14i/P14g/P14h markdown naming and format convention. A new
small script (not an edit to `p14i_export_sample_text.py`, which has no
CLI/generic entry point) following its exact CONFIGS-tuple pattern."""
import json

CONFIGS = [
    (
        "outputs/p14i/phase_c/posbias_c_alpha0.3/posbias_c_alpha0.3_n1000.json",
        "sample_text/p14i_posbias_c_alpha0.3_1000samples.md",
        "# P14i Phase C -- position-bias Arm C (alpha=0.30), N=1000 generated samples",
        "MLP architecture, `position_bias_enabled=True`, `position_bias_init_alpha=0.30` -- "
        "a stronger bias than Phase A's Arm B (alpha=0.15), evaluated per the Phase C "
        "correction: the Phase A native-schedule reference actually measured a TRAINED "
        "adaptive policy, not the generator's own native planner, invalidating the original "
        "alpha-selection rationale. Proven byte-identical to the Transformer architecture via "
        "`p14i_posbias_equivalence_check.py --pairs c_alpha0.3:0.30` (8/8 seeds), so only MLP "
        "was dispatched for production. Same calibrated-intercept/zero-residual-head machinery "
        "as every other position-bias arm.",
    ),
    (
        "outputs/p14i/phase_c/posbias_d_alpha0.5/posbias_d_alpha0.5_n1000.json",
        "sample_text/p14i_posbias_d_alpha0.5_1000samples.md",
        "# P14i Phase C -- position-bias Arm D (alpha=0.50), N=1000 generated samples",
        "MLP architecture, `position_bias_enabled=True`, `position_bias_init_alpha=0.50` -- "
        "the strongest bias tested in this project to date. Proven byte-identical to the "
        "Transformer architecture via `p14i_posbias_equivalence_check.py --pairs "
        "d_alpha0.5:0.50` (8/8 seeds), so only MLP was dispatched for production. See "
        "`docs/p14i_c_position_bias.md` for the corrected native-schedule comparison and "
        "final text-quality-based recommendation.",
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
