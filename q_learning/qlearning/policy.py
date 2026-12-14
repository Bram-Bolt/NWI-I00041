"""Policy export and live use."""

import json

from .config import (
    NOVELTY_THRESHOLD,
    REPEATED_DIVERSITY_EPS,
    STEP_EDGES,
    FEATURE_SETS,
    output_path,
)
from .features import (
    is_repeated_diversity,
    next_zero_novelty_run,
    novelty_bin_of,
    step_bin_of,
)


def export_q_policy(fitted_model, filename="q_stop_policy.json"):
    """Export a fitted FQI model as a compact JSON policy file in OUTPUT_DIR."""
    policy_data = {
        "order": fitted_model.feature_fallback_order,
        "n_min": fitted_model.min_state_samples,
        "lam": fitted_model.step_cost,
        "step_edges": STEP_EDGES,
        "feats": FEATURE_SETS,
        "rp_eps": REPEATED_DIVERSITY_EPS,
        "nb_threshold": NOVELTY_THRESHOLD,
        "tables": {
            feature_set: [
                {
                    "state": list(state),
                    "q": q_value,
                    "n": state_sample_counts[state]
                }
                for state, q_value in state_action_values.items()
            ]
            for feature_set, (
                state_action_values,
                state_sample_counts
            ) in fitted_model.tables.items()
        },
    }

    path = output_path(filename)

    with open(path, "w") as output_file:
        json.dump(policy_data, output_file, indent=1)

    return path


class QStopPolicy:
    """
    Live implementation of the FQI stopping policy.

    Call reset() at the start of every question.
    """

    def __init__(self, policy_path):
        with open(policy_path) as policy_file:
            policy_data = json.load(policy_file)

        # The feature code in this module must match what the policy was fit on
        expected = {
            "step_edges": STEP_EDGES,
            "rp_eps": REPEATED_DIVERSITY_EPS,
            "nb_threshold": NOVELTY_THRESHOLD,
        }
        for key, value in expected.items():
            if policy_data[key] != value:
                raise ValueError(f"Policy has {key}={policy_data[key]}, code has {value}")

        self.feature_fallback_order = policy_data["order"]
        self.min_state_samples = policy_data["n_min"]
        self.feature_definitions = policy_data["feats"]

        self.state_value_tables = {
            feature_set: {
                tuple(record["state"]): (record["q"], record["n"])
                for record in state_records
            }
            for feature_set, state_records in policy_data["tables"].items()
        }

        self.reset()

    def reset(self):
        """Reset the zero-novelty counter for a new question."""
        self.zero_novelty_run = 0

    def decide(self, step_idx, novelty, query_diversity, is_last_step=False):
        """Return "continue" or "stop"."""
        self.zero_novelty_run = next_zero_novelty_run(self.zero_novelty_run, novelty)

        if is_last_step:
            return "stop"

        state_features = {
            "step_bin": step_bin_of(step_idx),
            "zero_novelty_run": self.zero_novelty_run,
            "novelty_bin": novelty_bin_of(novelty),
            "repeated_diversity": is_repeated_diversity(query_diversity),
        }

        for feature_set in self.feature_fallback_order:
            current_state = tuple(
                int(state_features[feature])
                for feature in self.feature_definitions[feature_set]
            )

            value, count = self.state_value_tables[feature_set].get(
                current_state, (0.0, 0)
            )

            # Only use sufficiently supported states
            if count >= self.min_state_samples:
                return "continue" if value > 0 else "stop"

        return "stop"
