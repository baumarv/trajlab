# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Figure style of trajlab: the palette, sizes and settings for Matplotlib and Plotly, and a hook for an external style.

One source for the figures of the documentation and the paper applications. The rules: one message per figure,
sans-serif text of 7 pt at print size, figures drawn at their print width, nothing told by colour alone (Rougier,
Droettboom & Bourne 2014, Ten simple rules for better figures, PLoS Comput Biol 10(9), e1003833). Data series use the
colour-blind safe palette of Okabe and Ito (Wong 2011, Points of view: Color blindness, Nature Methods 8, 441); text,
context and the one accent of a figure use a navy and teal palette. 7 pt text at final size follows the artwork
sizing of Elsevier.

Usage::

    import matplotlib.pyplot as plt
    from trajlab.visualization import style

    with plt.rc_context(style.matplotlib_rc()):
        fig, ax = plt.subplots(figsize=style.figure_size_in(0.5))
        ax.plot(t, v, color=style.CAR, ls=style.LINESTYLE["car"])
        fig.savefig("figure.png", dpi=300)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = [
    "ACCENT",
    "BAND",
    "CAR",
    "CLASS_COLOURS",
    "CONTEXT",
    "ERROR",
    "ESTIMATE",
    "ESTIMATE_FILL",
    "FONT_FAMILY",
    "GRID",
    "HGV",
    "LANE_CENTRE",
    "LINESTYLE",
    "MEDIUM_VEHICLE",
    "PANEL_PT",
    "REFERENCE",
    "SECONDARY",
    "TEXT",
    "TEXTWIDTH_PT",
    "TEXT_PT",
    "figure_size_in",
    "matplotlib_rc",
    "new_axes",
    "plotly_axis",
    "plotly_layout",
    "use_style",
]

# --- text, context and accent ----------------------------------------------------------------------------------------
#: Text, axes and ticks.
TEXT = "#002D4C"
#: Grid, and context drawn thin: other lanes, other vehicles.
GRID = CONTEXT = "#DAE1E6"
#: Lane centres (dashed) and secondary lines.
LANE_CENTRE = "#A8B9C4"
#: Secondary text, and the reference of a comparison (e.g. highD, provider labels; solid, thicker, labelled).
SECONDARY = REFERENCE = "#6F8899"
#: Background band; lanes drawn as areas alternate between it and white.
BAND = "#F2F5F7"
#: The estimated result a figure highlights (one per figure, with a label) and its area.
ESTIMATE, ESTIMATE_FILL = "#009682", "#CDEAE6"
#: The one accent of a figure: a sequence or a boundary, e.g. a camera hand-over (dashed) or the window of a lane
#: change (shaded).
ACCENT = "#C2410C"

# --- data series (Okabe-Ito) -----------------------------------------------------------------------------------------
CAR = "#0072B2"
HGV = "#E69F00"
MEDIUM_VEHICLE = "#009E73"
#: Errors and anomalies, one kind per figure, always with a marker (cross).
ERROR = "#CC79A7"
#: Line style per vehicle class, so that the classes differ without colour.
LINESTYLE = {"car": "-", "hgv": "--", "medium": ":"}

#: Colours of the merge classes.
CLASS_COLOURS = {
    "free": "#9ca3af",
    "cooperative": "#2563eb",
    "cooperative_lane_change": "#06b6d4",
    "forced": "#dc2626",
    "unclear": "#a855f7",
    "no_lag": "#d4d4d4",
}

# --- sizes -----------------------------------------------------------------------------------------------------------
#: Print width of a full-width figure [pt]: 165 mm, the text width of the elsarticle 3p layout.
TEXTWIDTH_PT = 468.0
#: Text size at print size [pt]; panel letters (a), (b) in bold at ``PANEL_PT`` [pt].
TEXT_PT, PANEL_PT = 7.0, 8.0
#: Sans-serif fonts in order of preference (the first one installed is used).
FONT_FAMILY = ("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")
#: Line widths [pt] of axes and ticks, grid and data.
AXIS_PT, GRID_PT, LINE_PT = 0.5, 0.4, 1.0
#: Tick length [pt].
TICK_LENGTH_PT = 2.5

_external: Callable[[Figure, Axes], object] | None = None


def figure_size_in(width_fraction: float = 1.0, aspect: float = 0.625) -> tuple[float, float]:
    """Return the size [in] of a figure drawn at its print width.

    Args:
        width_fraction: Share of the full print width ``TEXTWIDTH_PT`` [-], 0 … 1.
        aspect: Height divided by width [-].

    Returns:
        ``(width, height)`` [in] for ``plt.subplots(figsize=...)``.
    """
    width = TEXTWIDTH_PT * width_fraction / 72.0
    return width, width * aspect


def matplotlib_rc() -> dict[str, Any]:  # Any: rcParams values of several types
    """Return the Matplotlib settings of the style, for ``plt.rc_context`` or ``plt.rcParams.update``.

    Returns:
        rcParams: sans-serif 7 pt text in ``TEXT``, open axes (left and bottom), light grid below the data, white
        background, fonts embedded as TrueType in PDF.
    """
    return {
        "font.family": "sans-serif",
        "font.sans-serif": list(FONT_FAMILY),
        "font.size": TEXT_PT,
        "axes.labelsize": TEXT_PT,
        "axes.titlesize": TEXT_PT,
        "xtick.labelsize": TEXT_PT,
        "ytick.labelsize": TEXT_PT,
        "legend.fontsize": TEXT_PT,
        "legend.frameon": False,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.linewidth": AXIS_PT,
        "xtick.major.width": AXIS_PT,
        "ytick.major.width": AXIS_PT,
        "xtick.major.size": TICK_LENGTH_PT,
        "ytick.major.size": TICK_LENGTH_PT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": GRID_PT,
        "lines.linewidth": LINE_PT,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }


def _plotly_font() -> dict[str, Any]:  # Any: font values
    """Return the Plotly font of the style: sans-serif, 7 pt, ``TEXT``."""
    return {"family": ", ".join((*FONT_FAMILY, "sans-serif")), "size": TEXT_PT, "color": TEXT}


def plotly_layout(width_pt: float = TEXTWIDTH_PT, height_pt: float = 190.0) -> dict[str, Any]:  # Any: layout values
    """Return the Plotly layout of the style, for a layout set in points (one layout unit = 1 pt).

    Args:
        width_pt: Print width [pt].
        height_pt: Print height [pt].

    Returns:
        Keywords of ``fig.update_layout``: size, font, white paper, no margins, no title, no Plotly legend.
    """
    return {
        "width": width_pt,
        "height": height_pt,
        "font": _plotly_font(),
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0, "pad": 0},
        "plot_bgcolor": "rgba(0,0,0,0)",
        "paper_bgcolor": "white",
        "showlegend": False,
        "title": None,
    }


def plotly_axis() -> dict[str, Any]:  # Any: axis values
    """Return the Plotly axis settings of the style, for ``fig.update_xaxes`` and ``fig.update_yaxes``.

    Returns:
        Axis keywords: open axes, outside ticks, light grid, 7 pt text.
    """
    return {
        "showline": True,
        "mirror": False,
        "linewidth": AXIS_PT,
        "linecolor": TEXT,
        "ticks": "outside",
        "tickwidth": AXIS_PT,
        "ticklen": TICK_LENGTH_PT,
        "tickcolor": TEXT,
        "showgrid": True,
        "gridcolor": GRID,
        "gridwidth": GRID_PT,
        "zeroline": False,
        "automargin": False,
        "title_standoff": 2,
        "tickfont": _plotly_font(),
        "title_font": _plotly_font(),
    }


def use_style(apply: Callable[[Figure, Axes], object] | None = None) -> None:
    """Register a callable run on every new figure (e.g. an external publication style).

    Args:
        apply: Called as ``apply(fig, ax)`` on every figure ``new_axes`` creates; None removes the hook.
    """
    global _external
    _external = apply


def new_axes(ax: Axes | None = None, figsize: tuple[float, float] = (6, 4)) -> tuple[Figure, Axes]:
    """Return the given axes and its figure, or a new figure with a light grid.

    Args:
        ax: Axes to draw into; a new figure is created when None.
        figsize: Size of a new figure [in].

    Returns:
        ``(fig, ax)``.
    """
    import matplotlib.pyplot as plt

    if ax is not None:
        return ax.figure, ax  # type: ignore[return-value]  # a Figure for top-level axes (typed Figure | SubFigure)
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(True, lw=0.3, alpha=0.5)
    if _external is not None:
        _external(fig, ax)
    return fig, ax
