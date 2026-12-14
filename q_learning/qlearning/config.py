"""Shared constants and output-path handling."""

from pathlib import Path

# Everything this project writes ends up here (gitignored)
OUTPUT_DIR = Path(__file__).resolve().parent / "../output"

STEP_EDGES = [0, 1, 2, 3, 4, 6, 9]

FEATURE_SETS = {
    "min": ["step_bin", "zero_novelty_run"],
    "rep": ["step_bin", "zero_novelty_run", "repeated_diversity"],
    "full": ["step_bin", "zero_novelty_run", "novelty_bin", "repeated_diversity"],
}

NOVELTY_THRESHOLD = 0.67
REPEATED_DIVERSITY_EPS = 1e-6
MAX_ZERO_NOVELTY_RUN = 3


def output_path(filename):
    """Path for a generated file, creating OUTPUT_DIR if needed."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename
