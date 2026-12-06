"""Shared plotting style and the few chart helpers several notebooks reuse.

Colours follow one fixed rule: categorical colours are assigned in a fixed
order (never cycled), magnitudes use a single-hue light-to-dark ramp, and
signed quantities (correlations, residuals) use a blue-grey-red diverging ramp
with a neutral midpoint. The categorical order is colour-vision-deficiency
checked for up to three series on scatter plots.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from numpy.typing import ArrayLike

# Fixed categorical order: blue, orange, aqua, yellow, magenta, green, violet, red.
SERIES = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "project_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "project_diverging", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c42b2c"]
)


def apply_style() -> None:
    """Set quiet axes, a recessive grid, and readable text for every figure."""

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.figsize": (7.5, 4.2),
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": TEXT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=list(SERIES)),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "font.size": 10,
        }
    )


def parity_plot(
    ax: Axes, observed: ArrayLike, predicted: ArrayLike, *, label: str = "model"
) -> None:
    """Predicted against observed calories with the line of perfect agreement."""

    truth = np.asarray(observed, dtype=float)
    guess = np.asarray(predicted, dtype=float)
    low = float(min(truth.min(), guess.min()))
    high = float(max(truth.max(), guess.max()))
    ax.plot([low, high], [low, high], color=NEUTRAL, linewidth=1.2, linestyle="--")
    ax.scatter(truth, guess, s=8, alpha=0.35, color=SERIES[0], linewidths=0)
    ax.set_xlabel("Observed calories (kcal)")
    ax.set_ylabel("Predicted calories (kcal)")
    ax.set_title(f"{label}: predicted vs observed")


def residual_plot(
    ax: Axes,
    predicted: ArrayLike,
    observed: ArrayLike,
    *,
    label: str = "model",
    color: str = SERIES[0],
) -> None:
    """Residuals (observed - predicted) against the prediction, with a zero line."""

    guess = np.asarray(predicted, dtype=float)
    residual = np.asarray(observed, dtype=float) - guess
    ax.axhline(0.0, color=NEUTRAL, linewidth=1.2)
    ax.scatter(guess, residual, s=8, alpha=0.35, color=color, linewidths=0)
    ax.set_xlabel("Predicted calories (kcal)")
    ax.set_ylabel("Residual: observed - predicted (kcal)")
    ax.set_title(f"{label}: residuals")


def finish(fig: plt.Figure) -> None:
    """Tighten the layout so labels never overlap."""

    fig.tight_layout()
