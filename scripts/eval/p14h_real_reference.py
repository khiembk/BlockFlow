"""P14h Phase 1: load the real packed-LM1B reference corpus with RAW TOKEN
IDS (not just decoded text) -- reuses the exact same dataset rows already
selected for MAUVE subset 0 of `outputs/p14g/mauve/reference_subsets_n1000.json`
(same dataset/tokenizer/skip_special_tokens settings, no new reference
needed), so every diagnostic in this phase that needs "real LM1B text" uses
the identical underlying 1000 rows. Token IDs are read directly from the
packed dataset, never inferred from decoded text (per the task's
instruction to prefer raw IDs and never infer SEP counts from decoded
text).
"""
import json

from src.datasets.preprocessed_dataset import load_preprocessed_dataset

REFERENCE_SUBSETS_PATH = "outputs/p14g/mauve/reference_subsets_n1000.json"


def load_real_reference_raw_ids(subset_id: int = 0):
    with open(REFERENCE_SUBSETS_PATH) as f:
        ref = json.load(f)
    subset = next(s for s in ref["subsets"] if s["subset_id"] == subset_id)
    dataset = load_preprocessed_dataset(ref["dataset_path"])
    raw_ids = []
    for idx in subset["indices"]:
        row = dataset[int(idx)]
        ids = row["input_ids"]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        raw_ids.append(ids)
    return raw_ids, subset["texts"], ref
