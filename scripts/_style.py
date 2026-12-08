"""Shared publication-quality matplotlib styling for cy_pipeflow figures.

Follows the Okabe-Ito colourblind-safe palette and clean editorial craft of
ktwyw/publication-figures (publication.mplstyle / manuscript.py), paired with
Seaborn-inspired perceptually uniform colormaps (crest, flare, YlGnBu_r).
"""

from __future__ import annotations

import numpy as np
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# Okabe-Ito colourblind-safe categorical palette (matches ktwyw/publication-figures)
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PINK = "#CC79A7"
ORANGE = "#E69F00"
SKY = "#56B4E9"
YELLOW = "#F0E442"

# Neutral inks and structural greys (from manuscript.py)
INK = "#272727"
GREY_DARK = "#4D4D4D"
GREY = "#767676"
GREY_LIGHT = "#CFCECE"
GRID = "#ECEFF2"
TINT_NEUTRAL = "#F5F7F9"

# Semantic aliases for readability
CRIMSON = VERMILLION
TEAL = GREEN
AMBER = ORANGE
PURPLE = PINK
SLATE = GREY
TINT_BLUE = "#D6EAF8"
TINT_RED = "#FBE5D6"

OKABE_ITO = [BLUE, VERMILLION, GREEN, PINK, ORANGE, SKY, YELLOW, INK]

# Seaborn-inspired perceptually uniform sequential colormaps (no seaborn dependency required)
CMAP_CREST = LinearSegmentedColormap.from_list(
    "seaborn_crest",
    ["#e2f2cb", "#a5dba9", "#5eb7a3", "#2f8c9a", "#245d88", "#1f3063"],
)
CMAP_CREST_R = CMAP_CREST.reversed()

CMAP_FLARE = LinearSegmentedColormap.from_list(
    "seaborn_flare",
    ["#f6d2b3", "#ea9673", "#d45862", "#a2316c", "#692266", "#351742"],
)
CMAP_FLARE_R = CMAP_FLARE.reversed()


def apply_journal_style() -> None:
    """Configure matplotlib rcParams after ktwyw/publication-figures + Seaborn."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.85,
        "axes.prop_cycle": mpl.cycler("color", OKABE_ITO),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.8,
        "ytick.major.size": 3.8,
        "xtick.minor.size": 2.1,
        "ytick.minor.size": 2.1,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "text.color": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": 8.6,
        "legend.handlelength": 1.8,
        "lines.linewidth": 1.9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def clean_axes(ax, *, grid: bool = True, minor_grid: bool = False, box: bool = False) -> None:
    """Style spines and whisper-subtle grids cleanly for publication plots."""
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    else:
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(INK)
            ax.spines[side].set_linewidth(0.75)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.85)
    if grid:
        ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
        if minor_grid:
            ax.grid(True, which="minor", color="#F5F7F9", lw=0.4, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def add_panel_badge(ax, label: str, x: float = -0.13, y: float = 1.04) -> None:
    """Place a bold lowercase panel letter ('a', 'b', ...) matching manuscript.py."""
    letter = label.strip("() ")
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5,
            fontweight="bold", color="black", va="bottom", ha="left")


def add_slope_triangle(ax, x0: float, y0: float, x1: float, slope: float,
                       label: str, *, above: bool = True, color: str = GREY) -> None:
    """Draw a crisp closed right-triangle slope indicator on a log-log plot."""
    y1 = y0 * (x1 / x0) ** slope
    if above:
        ax.plot([x0, x1, x1, x0], [y0, y0, y1, y0], color=color, lw=1.0, zorder=4)
        ax.text(x1 * 1.14, np.sqrt(y0 * y1), label, color=color,
                fontsize=8.4, ha="left", va="center")
    else:
        ax.plot([x0, x0, x1, x0], [y0, y1, y1, y0], color=color, lw=1.0, zorder=4)
        ax.text(x0 * 0.88, np.sqrt(y0 * y1), label, color=color,
                fontsize=8.4, ha="right", va="center")


def style_3d_panes(ax) -> None:
    """Apply the clean bare, pale 3-D pane styling of ktwyw/publication-figures fig150."""
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(GREY_LIGHT)
        axis.line.set_color(GREY)
        axis.line.set_linewidth(0.6)
