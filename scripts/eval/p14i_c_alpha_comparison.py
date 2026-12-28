"""P14i Phase C: compares the corrected native schedule reference against the
corrected 100k-schedule simulation for alpha in {0, 0.15, 0.30, 0.50},
replacing Phase A's ad-hoc, never-committed `alpha_selection.json` (confirmed
via repo-wide grep + `git log` to have no producing script at all) with a
real, reproducible script.

Purely descriptive/diagnostic -- per the task, BOTH alpha=0.30 and alpha=0.50
are evaluated regardless of which is "closest" to native by any metric; this
script does not gate or select anything.
"""
import json

NATIVE_PATH = "outputs/p14i/phase_c/simulation/native_schedule_reference.json"
SIMULATION_PATH = "outputs/p14i/phase_c/simulation/schedule_simulation.json"
OUT_PATH = "outputs/p14i/phase_c/simulation/schedule_comparison.json"
ALPHAS = [0.0, 0.15, 0.30, 0.50]


def main():
    with open(NATIVE_PATH) as f:
        native = json.load(f)["metrics"]
    with open(SIMULATION_PATH) as f:
        sim = json.load(f)

    native_offset = native["mean_offset"]
    native_frontier_rate = native["frontier_hit_rate"]

    table = []
    for alpha in ALPHAS:
        m = sim[f"alpha_{alpha}"]
        table.append({
            "alpha": alpha,
            "mean_offset": m["mean_offset"],
            "abs_offset_diff_from_native": abs(m["mean_offset"] - native_offset),
            "frontier_hit_rate": m["frontier_hit_rate"],
            "abs_frontier_diff_from_native": abs(m["frontier_hit_rate"] - native_frontier_rate),
            "mean_rounds": m["mean_rounds"],
        })

    closest_by_offset = min(table, key=lambda r: r["abs_offset_diff_from_native"])
    closest_by_frontier = min(table, key=lambda r: r["abs_frontier_diff_from_native"])

    out = {
        "native_mean_offset": native_offset,
        "native_frontier_hit_rate": native_frontier_rate,
        "native_mean_rounds": native["mean_rounds"],
        "table": table,
        "closest_alpha_by_mean_offset": closest_by_offset["alpha"],
        "closest_alpha_by_frontier_hit_rate": closest_by_frontier["alpha"],
        "note": "descriptive only -- both alpha=0.30 and alpha=0.50 are evaluated "
                "regardless of this comparison, per the task's explicit instruction. "
                "The two metrics can disagree on which alpha is 'closest'; both are "
                "reported rather than collapsed into one ranking.",
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
