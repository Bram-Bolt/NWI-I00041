"""Tabular fitted Q-iteration on logged transitions."""

from collections import defaultdict

import numpy as np


class FQI:
    """
    Tabular fitted Q-iteration on logged transitions.

    Stopping is terminal with reward 0 (previously accumulated return
    is already banked).

    Continuing at step t:
        reward = delta_coverage + beta * delta_correctness - step_cost

    Total return = coverage at stopping - step_cost * number of steps.
    """

    def __init__(
        self,
        feature_set="min",
        step_cost=0.005,
        correctness_weight=0.0,
        min_state_samples=8,
        num_iterations=40,
    ):
        self.feature_set = feature_set
        self.step_cost = step_cost
        self.correctness_weight = correctness_weight
        self.min_state_samples = min_state_samples
        self.num_iterations = num_iterations

        self.feature_fallback_order = (
            [feature_set] if feature_set == "min" else [feature_set, "min"]
        )

    def _fit_one(self, training_questions, feature_set):
        transitions_by_state = defaultdict(list)

        for question in training_questions:
            state_sequence = question["state_keys"][feature_set]

            for step_idx in range(question["num_steps"] - 1):
                coverage_change = (
                    question["answer_coverage"][step_idx + 1]
                    - question["answer_coverage"][step_idx]
                )

                correctness_change = (
                    question["correctness"][step_idx + 1]
                    - question["correctness"][step_idx]
                )

                reward = (
                    coverage_change
                    + self.correctness_weight * correctness_change
                    - self.step_cost
                )

                current_state = state_sequence[step_idx]
                next_state = state_sequence[step_idx + 1]

                transitions_by_state[current_state].append(
                    (reward, next_state)
                )

        state_values = {}

        for _ in range(self.num_iterations):
            state_action_values = {
                state: float(
                    np.mean([
                        reward + state_values.get(next_state, 0.0)
                        for reward, next_state in transitions
                    ])
                )
                for state, transitions in transitions_by_state.items()
            }

            state_values = {
                state: max(0.0, value)
                for state, value in state_action_values.items()
            }

        state_sample_counts = {
            state: len(transitions)
            for state, transitions in transitions_by_state.items()
        }

        return state_action_values, state_sample_counts

    def fit(self, training_questions):
        self.tables = {
            feature_set: self._fit_one(training_questions, feature_set)
            for feature_set in self.feature_fallback_order
        }

        self.num_fallbacks = 0
        self.num_decisions = 0

        return self

    def cont(self, question, step_idx):
        # The final logged step is a forced stopping point
        if step_idx >= question["num_steps"] - 1:
            return False

        self.num_decisions += 1

        for fallback_idx, feature_set in enumerate(self.feature_fallback_order):
            state_action_values, sample_counts = self.tables[feature_set]
            current_state = question["state_keys"][feature_set][step_idx]

            if sample_counts.get(current_state, 0) >= self.min_state_samples:
                self.num_fallbacks += (fallback_idx > 0)
                return state_action_values[current_state] > 0

        # No sufficiently supported state: stop
        self.num_fallbacks += 1
        return False
