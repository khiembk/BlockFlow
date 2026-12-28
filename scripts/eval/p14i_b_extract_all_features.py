"""P14i Phase B: pre-extract (or verify-and-reuse) GPT-2-small features for
all 9 corpora into outputs/p14i/phase_b_reward/features/, independent of the
cluster model (cluster assignment happens later, in the scorer scripts)."""
import argparse
import json

from scripts.eval.p14i_b_common import MANIFEST_PATH, POLICIES_9, get_or_verify_features
from src.rl.budget_rewards import Gpt2SmallScorer
from src.rl.density_features import extract_last_token_hidden_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)["policies"]

    scorer = Gpt2SmallScorer(device=args.device, model_name="gpt2")
    for policy in POLICIES_9:
        entry = manifest[policy]
        features, verification = get_or_verify_features(policy, entry["path"], scorer, extract_last_token_hidden_batch)
        print(f"{policy}: features shape={features.shape} verification={verification}")


if __name__ == "__main__":
    main()
