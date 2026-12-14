"""Replay baselines, cross-validation, matched-cost comparison and sweeps."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import FEATURE_SETS
from .fqi import FQI


def replay(questions, stop_fn):
    searches_used = []
    final_coverage = []
    final_correctness = []

    for question in questions:
        stopping_step = question["num_steps"] - 1

        for step_idx in range(question["num_steps"]):
            if stop_fn(question, step_idx):
                stopping_step = step_idx
                break

        searches_used.append(stopping_step + 1)
        final_coverage.append(question["answer_coverage"][stopping_step])
        final_correctness.append(question["correctness"][stopping_step])

    return (
        np.mean(searches_used),
        np.mean(final_coverage),
        np.mean(final_correctness),
    )


def run_baselines(questions_by_id):
    questions = list(questions_by_id.values())

    results = {
        "no control": replay(questions, lambda question, step: False)
    }

    # Fixed search budgets
    for search_cap in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]:
        results[f"cap {search_cap}"] = replay(
            questions,
            lambda question, step, cap=search_cap: step >= cap
        )

    # Stop after a specified number of consecutive zero-novelty steps
    for run_length in [2, 3, 4]:
        results[f"{run_length} zero-nov"] = replay(
            questions,
            lambda question, step, run_length=run_length:
                step >= run_length - 1
                and all(
                    question["state_keys"]["min"][idx][1] > 0
                    for idx in range(step - run_length + 1, step + 1)
                )
                if step - run_length + 1 >= 0
                else False
        )

    return pd.DataFrame(
        results,
        index=["searches", "acov", "corr"]
    ).T


def cv_eval(
    questions_by_id,
    feature_set,
    step_cost,
    correctness_weight=0.0,
    min_state_samples=8,
    seeds=range(10),
    num_folds=5,
):
    question_ids = np.array(list(questions_by_id))
    evaluation_results = []

    for random_seed in seeds:
        searches_used = []
        final_coverage = []
        final_correctness = []
        total_fallbacks = 0
        total_decisions = 0

        for train_indices, test_indices in KFold(
            num_folds,
            shuffle=True,
            random_state=random_seed
        ).split(question_ids):

            model = FQI(
                feature_set,
                step_cost,
                correctness_weight,
                min_state_samples
            ).fit([
                questions_by_id[question_id]
                for question_id in question_ids[train_indices]
            ])

            test_questions = [
                questions_by_id[question_id]
                for question_id in question_ids[test_indices]
            ]

            for question in test_questions:
                stopping_step = question["num_steps"] - 1

                for step_idx in range(question["num_steps"]):
                    if not model.cont(question, step_idx):
                        stopping_step = step_idx
                        break

                searches_used.append(stopping_step + 1)
                final_coverage.append(
                    question["answer_coverage"][stopping_step]
                )
                final_correctness.append(
                    question["correctness"][stopping_step]
                )

            total_fallbacks += model.num_fallbacks
            total_decisions += model.num_decisions

        evaluation_results.append((
            np.mean(searches_used),
            np.mean(final_coverage),
            np.mean(final_correctness),
            total_fallbacks / max(total_decisions, 1),
        ))

    return pd.DataFrame(
        evaluation_results,
        columns=["searches", "acov", "corr", "fallback"]
    )


def oof_per_question(
    questions_by_id,
    feature_set,
    step_cost,
    correctness_weight=0.0,
    min_state_samples=8,
    seeds=range(10),
    num_folds=5,
):
    """
    Out-of-fold stopping outcomes per question, averaged over CV seeds.

    Returns DataFrame(searches, acov, corr) indexed by question ID.
    """

    question_ids = np.array(list(questions_by_id))
    outcomes_by_question = {
        question_id: []
        for question_id in question_ids
    }

    for random_seed in seeds:
        for train_indices, test_indices in KFold(
            num_folds,
            shuffle=True,
            random_state=random_seed
        ).split(question_ids):

            model = FQI(
                feature_set,
                step_cost,
                correctness_weight,
                min_state_samples
            ).fit([
                questions_by_id[question_id]
                for question_id in question_ids[train_indices]
            ])

            for question_id in question_ids[test_indices]:
                question = questions_by_id[question_id]
                stopping_step = question["num_steps"] - 1

                for step_idx in range(question["num_steps"]):
                    if not model.cont(question, step_idx):
                        stopping_step = step_idx
                        break

                outcomes_by_question[question_id].append((
                    stopping_step + 1,
                    question["answer_coverage"][stopping_step],
                    question["correctness"][stopping_step],
                ))

    return pd.DataFrame(
        {
            question_id: np.mean(outcomes, axis=0)
            for question_id, outcomes in outcomes_by_question.items()
        },
        index=["searches", "acov", "corr"]
    ).T


def cap_matrix(questions_by_id, question_ids, max_search_cap=20):
    searches_matrix = np.array([
        [
            min(search_cap, questions_by_id[question_id]["num_steps"] - 1) + 1
            for search_cap in range(max_search_cap + 1)
        ]
        for question_id in question_ids
    ], dtype=float)

    coverage_matrix = np.array([
        [
            questions_by_id[question_id]["answer_coverage"][
                min(search_cap, questions_by_id[question_id]["num_steps"] - 1)
            ]
            for search_cap in range(max_search_cap + 1)
        ]
        for question_id in question_ids
    ])

    return searches_matrix, coverage_matrix


def matched_cost_delta(
    questions_by_id,
    oof_results,
    num_bootstrap_samples=2000,
    random_seed=0,
):
    """
    Difference between learned-policy coverage and fixed-cap coverage
    interpolated at the same mean number of searches.

    Bootstrap confidence interval over questions.
    """

    question_ids = list(oof_results.index)

    searches_matrix, coverage_matrix = cap_matrix(
        questions_by_id,
        question_ids
    )

    rng = np.random.default_rng(random_seed)

    policy_searches = oof_results.searches.values
    policy_coverage = oof_results.acov.values

    bootstrap_differences = []

    for _ in range(num_bootstrap_samples):
        bootstrap_indices = rng.integers(
            0,
            len(question_ids),
            len(question_ids)
        )

        baseline_mean_searches = searches_matrix[bootstrap_indices].mean(axis=0)
        baseline_mean_coverage = coverage_matrix[bootstrap_indices].mean(axis=0)

        bootstrap_policy_searches = policy_searches[bootstrap_indices].mean()
        bootstrap_policy_coverage = policy_coverage[bootstrap_indices].mean()

        matched_baseline_coverage = np.interp(
            bootstrap_policy_searches,
            baseline_mean_searches,
            baseline_mean_coverage
        )

        bootstrap_differences.append(
            bootstrap_policy_coverage - matched_baseline_coverage
        )

    # Point estimate using the full dataset
    baseline_mean_searches = searches_matrix.mean(axis=0)
    baseline_mean_coverage = coverage_matrix.mean(axis=0)

    matched_baseline_coverage = np.interp(
        policy_searches.mean(),
        baseline_mean_searches,
        baseline_mean_coverage
    )

    point_estimate = policy_coverage.mean() - matched_baseline_coverage

    confidence_interval = np.percentile(
        bootstrap_differences,
        [2.5, 97.5]
    )

    return point_estimate, confidence_interval


def state_space_summary(questions_by_id, min_state_samples=8):
    """State-space size and transition density per feature set."""
    rows = {}

    for feature_set in FEATURE_SETS:
        counts = pd.Series([
            state
            for question in questions_by_id.values()
            for state in question["state_keys"][feature_set][:-1]
        ]).value_counts()

        rows[feature_set] = {
            "unique_states": len(counts),
            "transitions": counts.sum(),
            "rare_states": (counts < min_state_samples).sum(),
            "median_transitions": counts.median(),
        }

    return pd.DataFrame(rows).T


def sweep_step_costs(questions_by_id, step_costs, feature_sets, seeds=range(10)):
    """Cross-validate every (feature set, step cost) combination."""
    sweep_results = []

    for feature_set in feature_sets:
        for step_cost in step_costs:
            cv_results = cv_eval(
                questions_by_id,
                feature_set,
                step_cost,
                seeds=seeds
            )

            sweep_results.append({
                "feature_set": feature_set,
                "step_cost": step_cost,
                "mean_searches": cv_results["searches"].mean(),
                "mean_coverage": cv_results["acov"].mean(),
                "mean_correctness": cv_results["corr"].mean(),
                "coverage_sd": cv_results["acov"].std(),
                "searches_sd": cv_results["searches"].std(),
                "mean_fallback_rate": cv_results["fallback"].mean(),
            })

    return (
        pd.DataFrame(sweep_results)
        .sort_values(["feature_set", "step_cost"])
        .reset_index(drop=True)
    )
