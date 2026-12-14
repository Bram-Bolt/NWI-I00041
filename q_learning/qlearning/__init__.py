"""
Stopping policies for iterative search, learned with tabular fitted Q-iteration.

Modules:
    config      constants and output-path handling
    features    state-feature discretisation
    data        load() and build()
    fqi         the FQI model
    evaluation  replay baselines, cross-validation, matched-cost delta, sweeps
    policy      export_q_policy() and QStopPolicy (live use)
    plotting    plot_coverage() and plot_exact_match()

All generated files go to config.OUTPUT_DIR.
"""

from .config import (
    FEATURE_SETS,
    MAX_ZERO_NOVELTY_RUN,
    NOVELTY_THRESHOLD,
    OUTPUT_DIR,
    REPEATED_DIVERSITY_EPS,
    STEP_EDGES,
    output_path,
)
from .data import build, load
from .evaluation import (
    cap_matrix,
    cv_eval,
    matched_cost_delta,
    oof_per_question,
    replay,
    run_baselines,
    state_space_summary,
    sweep_step_costs,
)
from .features import (
    is_repeated_diversity,
    next_zero_novelty_run,
    novelty_bin_of,
    step_bin_of,
)
from .fqi import FQI
from .plotting import plot_coverage, plot_exact_match, plot_style
from .policy import QStopPolicy, export_q_policy

__all__ = [
    "FEATURE_SETS", "MAX_ZERO_NOVELTY_RUN", "NOVELTY_THRESHOLD", "OUTPUT_DIR",
    "REPEATED_DIVERSITY_EPS", "STEP_EDGES", "output_path",
    "build", "load",
    "cap_matrix", "cv_eval", "matched_cost_delta", "oof_per_question",
    "replay", "run_baselines", "state_space_summary", "sweep_step_costs",
    "is_repeated_diversity", "next_zero_novelty_run", "novelty_bin_of", "step_bin_of",
    "FQI", "plot_coverage", "plot_exact_match", "plot_style",
    "QStopPolicy", "export_q_policy",
]
