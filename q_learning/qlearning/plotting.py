"""Figures: coverage and exact match against search cost."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from .config import output_path

# (feature set, panel title, colour-blind-safe colour, marker)
POLICY_PANELS = [
    ("min", "(b) MDP: min", "#D55E00", "s"),
    ("rep", "(c) MDP: rep", "#009E73", "^"),
    ("full", "(d) MDP: full", "#CC79A7", "D"),
]

FIXED_CAP_COLOR = "#0072B2"

# "text" = full page width (figure*), "column" = one column (figure)
BASE_FONT_SIZES = {"text": 10.5, "column": 9}

ANNOTATED_STEP_COSTS = {
    "text": [0.02, 0.005, 0.002, 0.001, 0.0001],
    "column": [0.02, 0.002, 0.0001],
}


def plot_style(width):
    base_size = BASE_FONT_SIZES[width]

    return {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": [
            "Linux Libertine O",
            "Libertinus Serif",
            "STIXGeneral",
            "DejaVu Serif"
        ],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.titlesize": base_size,
        "axes.labelsize": base_size + 1.5,
        "xtick.labelsize": base_size,
        "ytick.labelsize": base_size,
        "legend.fontsize": base_size,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5 if width == "column" else 4.5,
    }


def _annotate_point(ax, text, x, y, color, font_size, dx=1, dy=-3):
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=font_size,
        color=color
    )


def _draw_panels(axes, base, sweep, width, base_column, sweep_column,
                 scale=1, label_offsets=None):
    """Draw the fixed-cap panel and the three learned-policy panels."""
    label_offsets = label_offsets or {}
    font_size = BASE_FONT_SIZES[width] - 2

    fixed = base[base.index.str.startswith("cap")]
    fixed_values = scale * fixed[base_column]
    cap_labels = [int(name.split()[1]) + 1 for name in fixed.index]

    no_control = base.loc["no control"]

    def draw_no_control(ax):
        ax.plot(
            no_control.searches, scale * no_control[base_column], "*",
            color="k", ls="none", ms=8, label="no control", zorder=10
        )

    # (a) Fixed search cap
    ax = axes[0]
    ax.plot(fixed.searches, fixed_values, "o-",
            color=FIXED_CAP_COLOR, label="fixed cap")
    draw_no_control(ax)

    for label, x, y in zip(cap_labels, fixed.searches, fixed_values):
        _annotate_point(ax, str(label), x, y, FIXED_CAP_COLOR, font_size)

    ax.set_title("(a) Fixed cap (labels: max. searches)")

    # (b)-(d) Learned stopping policies
    for ax, (feature_set, title, color, marker) in zip(axes[1:], POLICY_PANELS):
        ax.plot(fixed.searches, fixed_values, "-",
                color="0.65", lw=1, label="fixed cap (reference)")

        policy = sweep[sweep.feature_set == feature_set].sort_values("mean_searches")
        values = scale * policy[sweep_column]

        ax.plot(policy.mean_searches, values, marker=marker, ls="--",
                color=color, label=f"learned ({feature_set})")
        draw_no_control(ax)

        for step_cost, x, y in zip(policy.step_cost, policy.mean_searches, values):
            if any(abs(step_cost - c) < 1e-9 for c in ANNOTATED_STEP_COSTS[width]):
                offset = next(
                    (o for c, o in label_offsets.items() if abs(step_cost - c) < 1e-9),
                    {}
                )
                _annotate_point(ax, f"{step_cost:g}", x, y, color, font_size, **offset)

        ax.set_title(title + r" (labels: $\lambda$)")


def _finish_figure(fig, axes, width, ylabel, legend_columns, name):
    """Shared labels and legend, then save to OUTPUT_DIR and show."""
    label_size = BASE_FONT_SIZES[width] + 1.5

    fig.supxlabel("Mean searches per question (cost)", fontsize=label_size)
    fig.supylabel(ylabel, fontsize=label_size)

    handles = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)

    fig.legend(
        handles.values(),
        handles.keys(),
        loc="outside upper center",
        ncols=legend_columns,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.0
    )

    # No bbox_inches="tight": preserve exact figure dimensions
    fig.savefig(output_path(f"{name}_{width}.pdf"))
    fig.savefig(output_path(f"{name}_{width}.png"), dpi=300)

    plt.show()


def plot_coverage(base, sweep, width="text"):
    """2x2 figure of article coverage against search cost."""
    figure_size = {"text": (7.0, 4.3), "column": (3.33, 3.3)}[width]

    with mpl.rc_context(plot_style(width)):
        fig, axes = plt.subplots(2, 2, figsize=figure_size, sharex=True,
                                 sharey=True, layout="constrained")
        axes = axes.ravel()

        _draw_panels(axes, base, sweep, width, "acov", "mean_coverage")

        axes[0].set_xlim(1.0, 14.8)
        axes[0].set_ylim(0.0695, 0.0955)

        _finish_figure(fig, axes, width, "Mean article coverage", 3, "coverage_2x2")


def plot_exact_match(base, sweep, width="text"):
    """2x2 figure of exact-match percentage against search cost (ACM SIGCONF sizes)."""
    figure_size = {"text": (7.0, 4.3), "column": (3.33, 3.9)}[width]

    with mpl.rc_context(plot_style(width)):
        fig, axes = plt.subplots(2, 2, figsize=figure_size, sharex=True,
                                 sharey=True, layout="constrained")
        axes = axes.ravel()

        _draw_panels(
            axes, base, sweep, width, "corr", "mean_correctness", scale=100,
            # Offset the 0.002 annotation to improve readability
            label_offsets={0.002: {"dx": -14, "dy": 20 if width == "text" else 14}}
        )

        # Shorter title for single-column layout
        if width == "column":
            titles = ["(a) Fixed cap"] + [panel[1] for panel in POLICY_PANELS]
            for ax, title in zip(axes, titles):
                ax.set_title(title)

        # Exact-match percentage at the no-control point
        no_control = base.loc["no control"]
        percentage = 100 * no_control["corr"]

        for ax in axes:
            ax.annotate(
                f"{percentage:.1f}%",
                (no_control.searches, percentage),
                xytext=(0, -6),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=BASE_FONT_SIZES[width] - 2,
                color="k"
            )

        axes[0].set_xlim(1.0, 15.0)
        axes[0].set_ylim(0, 5.5)
        axes[0].yaxis.set_major_locator(mpl.ticker.MultipleLocator(1))
        axes[0].yaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.5))

        for ax in axes:
            ax.grid(axis="y", which="minor", alpha=0.12)

        _finish_figure(
            fig, axes, width, "Exact match (% of questions)",
            2 if width == "column" else 3, "exact_match_2x2"
        )
