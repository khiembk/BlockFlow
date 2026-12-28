"""P14i Phase C: final 6-corpus comparison table (native, step0, alpha=0,
alpha=0.15, alpha=0.30, alpha=0.50). native/step0 are reused verbatim from
P14h's existing scored outputs; alpha=0/alpha=0.15 are reused verbatim from
Phase A's existing scored outputs. Only alpha=0.30/0.50 (Arms C/D) are newly
scored in Phase C via the SAME scripts (compute_gen_ppl.py,
compute_gen_ppl_flm.py, robust_mauve_bootstrap.py, p14i_aggregate_diversity.py)
-- nothing is regenerated or rescored for the other four corpora.

mean_nfe/mean_rounds come directly from each corpus's own merged n1000.json
metadata/records (present uniformly for every corpus since P14h), not from a
separate "diversity" aggregation step -- avoids depending on whether a
diversity_stats.json entry exists for native/step0 (it does not; P14h
recorded entropy/rep-4gram/SEP stats across several separate files instead
of p14i_aggregate_diversity.py's single-file convention).
"""
import json

# (label, n1000_json, cleanppl_json, flmppl_json, mauve_summary_json, diversity_entry_source)
# diversity_entry_source is either ("diversity_stats_json", path, key) for the
# p14i-style single aggregated file, or ("sep_and_length_stats_json", path, key)
# for P14h's older per-metric file (no filtered-entropy/rep4gram there --
# those are read from the mauve summary's own generated_text_diagnostics
# instead, which P14h's robust_mauve_bootstrap.py already computes for every
# corpus regardless of phase).
CORPORA = [
    {
        "label": "native",
        "n1000_json": "outputs/p14h/phase1/native/native_n1000.json",
        "cleanppl_json": "outputs/p14h/phase1/metrics/native_cleanppl.json",
        "flmppl_json": "outputs/p14h/phase1/metrics/native_flmppl.json",
        "mauve_summary_json": "outputs/p14h/phase1/mauve/native_summary.json",
        "sep_stats_json": "outputs/p14h/phase1/metrics/sep_and_length_stats.json",
        "sep_stats_key": "native",
    },
    {
        "label": "step0",
        "n1000_json": "outputs/p14h/phase1/step0/step0_n1000.json",
        "cleanppl_json": "outputs/p14h/phase1/metrics/step0_cleanppl.json",
        "flmppl_json": "outputs/p14h/phase1/metrics/step0_flmppl.json",
        "mauve_summary_json": "outputs/p14h/phase1/mauve/step0_summary.json",
        "sep_stats_json": "outputs/p14h/phase1/metrics/sep_and_length_stats.json",
        "sep_stats_key": "step0",
    },
    {
        "label": "alpha_0.0",
        "n1000_json": "outputs/p14i/phase_a/posbias_a_alpha0/posbias_a_alpha0_n1000.json",
        "cleanppl_json": "outputs/p14i/phase_a/metrics/posbias_a_alpha0_cleanppl.json",
        "flmppl_json": "outputs/p14i/phase_a/metrics/posbias_a_alpha0_flmppl.json",
        "mauve_summary_json": "outputs/p14i/phase_a/mauve/posbias_a_alpha0_summary.json",
        "diversity_stats_json": "outputs/p14i/phase_a/metrics/diversity_stats.json",
        "diversity_stats_key": "posbias_a_alpha0",
    },
    {
        "label": "alpha_0.15",
        "n1000_json": "outputs/p14i/phase_a/posbias_b_alpha0.15/posbias_b_alpha0.15_n1000.json",
        "cleanppl_json": "outputs/p14i/phase_a/metrics/posbias_b_alpha0.15_cleanppl.json",
        "flmppl_json": "outputs/p14i/phase_a/metrics/posbias_b_alpha0.15_flmppl.json",
        "mauve_summary_json": "outputs/p14i/phase_a/mauve/posbias_b_alpha0.15_summary.json",
        "diversity_stats_json": "outputs/p14i/phase_a/metrics/diversity_stats.json",
        "diversity_stats_key": "posbias_b_alpha0.15",
    },
    {
        "label": "alpha_0.30",
        "n1000_json": "outputs/p14i/phase_c/posbias_c_alpha0.3/posbias_c_alpha0.3_n1000.json",
        "cleanppl_json": "outputs/p14i/phase_c/metrics/posbias_c_alpha0.3_cleanppl.json",
        "flmppl_json": "outputs/p14i/phase_c/metrics/posbias_c_alpha0.3_flmppl.json",
        "mauve_summary_json": "outputs/p14i/phase_c/mauve/posbias_c_alpha0.3_summary.json",
        "diversity_stats_json": "outputs/p14i/phase_c/metrics/diversity_stats.json",
        "diversity_stats_key": "posbias_c_alpha0.3",
    },
    {
        "label": "alpha_0.50",
        "n1000_json": "outputs/p14i/phase_c/posbias_d_alpha0.5/posbias_d_alpha0.5_n1000.json",
        "cleanppl_json": "outputs/p14i/phase_c/metrics/posbias_d_alpha0.5_cleanppl.json",
        "flmppl_json": "outputs/p14i/phase_c/metrics/posbias_d_alpha0.5_flmppl.json",
        "mauve_summary_json": "outputs/p14i/phase_c/mauve/posbias_d_alpha0.5_summary.json",
        "diversity_stats_json": "outputs/p14i/phase_c/metrics/diversity_stats.json",
        "diversity_stats_key": "posbias_d_alpha0.5",
    },
]

OUT_PATH = "outputs/p14i/phase_c/comparison_table.json"


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def build_row(spec):
    missing = []
    row = {"label": spec["label"]}

    n1000 = _load(spec["n1000_json"])
    if n1000 is not None:
        meta = n1000["metadata"]
        records = n1000["records"]
        row["mean_nfe"] = meta["mean_nfe"]
        row["mean_rounds"] = sum(r["num_rounds"] for r in records) / len(records)
    else:
        missing.append("n1000_json")

    cleanppl = _load(spec["cleanppl_json"])
    row["clean_genppl"] = cleanppl["gen_ppl"] if cleanppl is not None else None
    if cleanppl is None:
        missing.append("cleanppl_json")

    flmppl = _load(spec["flmppl_json"])
    row["flm_genppl"] = flmppl["gen_ppl_flm_compatible"] if flmppl is not None else None
    if flmppl is None:
        missing.append("flmppl_json")

    mauve = _load(spec["mauve_summary_json"])
    if mauve is not None:
        row["mauve_mean"] = mauve["mauve"]["mean"]
        row["mauve_subset_sd"] = mauve["mauve"]["sample_std"]
        row["mauve_per_subset"] = [s["mauve"] for s in mauve["mauve_scores"]]
        gen_diag = mauve.get("generated_text_diagnostics", {})
        row["filtered_entropy_from_mauve_diag"] = gen_diag.get("entropy_nats")
        row["rep_4grams_from_mauve_diag"] = gen_diag.get("repeated_4gram_fraction")
    else:
        missing.append("mauve_summary_json")

    if "diversity_stats_json" in spec:
        div_all = _load(spec["diversity_stats_json"])
        div = div_all.get(spec["diversity_stats_key"]) if div_all is not None else None
        if div is not None:
            row["filtered_entropy"] = div["mean_filtered_entropy"]
            row["rep_4grams"] = div["mean_rep4"]
            row["mean_sep_count"] = div["mean_sep_per_sample"]
        else:
            missing.append("diversity_stats_json")
    elif "sep_stats_json" in spec:
        sep_all = _load(spec["sep_stats_json"])
        sep = sep_all.get(spec["sep_stats_key"]) if sep_all is not None else None
        if sep is not None:
            row["mean_sep_count"] = sep["mean_sep_count"]
            # P14h never computed per-corpus filtered-entropy/rep-4gram the
            # same way as p14i_aggregate_diversity.py -- fall back to the
            # mauve summary's own generated_text_diagnostics (computed
            # identically for every corpus regardless of phase).
            row["filtered_entropy"] = row.get("filtered_entropy_from_mauve_diag")
            row["rep_4grams"] = row.get("rep_4grams_from_mauve_diag")
        else:
            missing.append("sep_stats_json")

    row["_missing"] = missing
    return row


def paired_mauve_deltas(rows_by_label, target_label, baseline_label):
    target = rows_by_label.get(target_label)
    baseline = rows_by_label.get(baseline_label)
    if target is None or baseline is None:
        return None
    t_subsets = target.get("mauve_per_subset")
    b_subsets = baseline.get("mauve_per_subset")
    if not t_subsets or not b_subsets or len(t_subsets) != len(b_subsets):
        return None
    deltas = [t - b for t, b in zip(t_subsets, b_subsets)]
    return {
        "target": target_label, "baseline": baseline_label,
        "per_subset_delta": deltas,
        "mean_delta": sum(deltas) / len(deltas),
    }


def main():
    rows = [build_row(spec) for spec in CORPORA]
    rows_by_label = {r["label"]: r for r in rows}

    comparisons = []
    for label in ["alpha_0.0", "alpha_0.15", "alpha_0.30", "alpha_0.50"]:
        for baseline in ["alpha_0.15", "native"]:
            if label == baseline:
                continue
            d = paired_mauve_deltas(rows_by_label, label, baseline)
            if d is not None:
                comparisons.append(d)

    out = {
        "rows": rows,
        "paired_mauve_deltas": comparisons,
        "note": (
            "native/step0/alpha_0.0/alpha_0.15 rows are reused verbatim from "
            "existing P14h / Phase A scored outputs -- never regenerated or "
            "rescored in Phase C. Only alpha_0.30/alpha_0.50 are new. "
            "mauve_per_subset reflects the SAME 5 N=1000 reference subsets "
            "(outputs/p14g/mauve/reference_subsets_n1000.json) scoring the "
            "SAME single generated corpus per row -- this measures reference-"
            "subset sampling noise, not generation-to-generation variance "
            "(single-seed generation throughout, as in every prior P14 phase). "
            "Similar schedule statistics alone do not establish better text "
            "quality -- see docs/p14i_c_position_bias.md for the final "
            "recommendation based on these measured scores."
        ),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    missing = {r["label"]: r["_missing"] for r in rows if r["_missing"]}
    if missing:
        print("WARNING: missing scored inputs:", json.dumps(missing, indent=2))
    print(json.dumps(out, indent=2))
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
