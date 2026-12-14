"""Data loading and state building."""

import numpy as np
import pandas as pd

from .config import FEATURE_SETS
from .features import (
    is_repeated_diversity,
    next_zero_novelty_run,
    novelty_bin_of,
    step_bin_of,
)


def load(path):
    df = pd.read_csv(path)
    df.columns = [
        "qid", "step", "nov", "div", "sim", "pcov", "acov", "corr"
    ]

    # Blank or invalid forced answers are counted as incorrect
    df["c"] = (df["corr"].astype(str) == "True").astype(float)

    return df


def build(df):
    questions = {}

    for question_id, question_df in df.groupby("qid"):
        question_df = question_df.sort_values("step")
        num_steps = len(question_df)

        novelty = question_df.nov.values
        diversity = question_df["div"].values

        step_bin = step_bin_of(question_df.step.values)

        zero_novelty_run = np.zeros(num_steps, dtype=int)
        previous_run = 0

        for step_idx in range(num_steps):
            previous_run = next_zero_novelty_run(previous_run, novelty[step_idx])
            zero_novelty_run[step_idx] = previous_run

        novelty_bin = novelty_bin_of(novelty)
        repeated_diversity = is_repeated_diversity(diversity)

        feature_values = {
            "step_bin": step_bin,
            "zero_novelty_run": zero_novelty_run,
            "novelty_bin": novelty_bin,
            "repeated_diversity": repeated_diversity,
        }

        # Construct discrete state representations
        state_keys = {
            feature_set: [
                tuple(int(feature_values[feature][step_idx]) for feature in features)
                for step_idx in range(num_steps)
            ]
            for feature_set, features in FEATURE_SETS.items()
        }

        questions[question_id] = {
            "num_steps": num_steps,
            "answer_coverage": question_df.acov.values,
            "correctness": question_df.c.values,
            "state_keys": state_keys,
        }

    return questions
