# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Plot style of the ANT 2027 paper figures (Plotly).

Mechanics adopted from the author's dissertation plot format (sizes in typographic points, exact
physical export size); where they conflict with the paper template, the template wins (Procedia, elsarticle 3p, one
column): text width 165 mm = 468 pt, Times, 8 pt labels, 7 pt ticks, thin axes, no titles inside the figure, bold 8 pt
panel letters, vector PDF.

Units: the layout is set in points, ``width = 468``, ``height ≤ 190``, fonts 8 / 7, line widths in pt, so that one
layout unit is 1 pt at 100 % size in the paper. Plotly draws in CSS pixels (1 px = 0.75 pt in Chrome's PDF), so the PDF is
written with ``scale = 96/72``; the PNG preview with ``scale = 600/72`` (600 dpi). Dense data are drawn as vectors (the
HGV density as filled rectangles per colour level, :func:`vector_heatmap`), so nothing in the PDF is rasterised.

Palette (checked for colour-vision deficiency and contrast on white; each colour only for its role): car deep blue,
HGV amber, highD grey (solid), provider finite differences light grey (dashed), errors / in-lane overtakings raspberry
(only for errors, always with a marker), teal spare accent, lanes ordinal light → dark teal, density white → amber →
dark brown; text / axes / grid #222 / #444 / #E6E6E6. Meaning is never carried by colour alone.

Usage::

    fig = go.Figure()
    xa, ya = box(fig, 1, left_mm=10, bottom_mm=9, w_mm=40, h_mm=38, height_mm=55)
    apply(fig, height_mm=55)            # after box(): styles the axes that exist
    ... traces ...
    panel_letters(fig, [("a", 0, 55)], height_mm=55)
    save(fig, FIGDIR / "fig1")          # fig1.pdf (vector, 165 x 55 mm) + fig1.png (600 dpi)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

# --- units: 1 layout unit = 1 pt -----------------------------------------------------------------------------------
PT_PER_MM = 72.0 / 25.4
PDF_SCALE = 96.0 / 72.0  # Chrome prints 1 CSS px as 0.75 pt
PNG_DPI = 600

# --- Procedia template ---------------------------------------------------------------------------------------------
TEXTWIDTH_MM = 165.0
FONT_FAMILY = "Times New Roman, TeX Gyre Termes, Times, serif"
LABEL_PT = 8.0
TICK_PT = 7.0
AXIS_LINE_PT = 0.5
TRACE_LINE_PT = 0.9  # curves 0.75-1.0 pt
MARKER_PT = 3.0  # markers >= 3 pt (minimum for print; crosses are drawn smaller)

# --- palette -------------------------------------------------------------------------------------------------------
CAR = "#2F5D9E"  # deep blue
HGV = "#CC7417"  # amber
HIGHD = "#7F7F7F"  # grey, solid
PROVIDER = "#BDBDBD"  # light grey, dashed
EVENT = "#A3195B"  # raspberry: errors only (crossing trajectories, wrong labels), always with a marker
ACCENT = "#2A9D8F"  # teal, spare third category
LANE_COLORS = {1: "#A7D7CF", 2: "#4BA89A", 3: "#1E6B61", 0: "#D9D4C7"}  # ordinal; 0 = auxiliary lane
LANE_TEXT = {1: "#222222", 2: "#222222", 3: "#FFFFFF", 0: "#222222"}
DENSITY = ["#FFFFFF", "#F3C48B", "#CC7417", "#7A3E05"]  # sequential, single hue
TEXT, AXES, GRID = "#222222", "#444444", "#E6E6E6"
CENTRE_LINE = "#222222"  # car lane centres on the density, 0.6 pt
CONTEXT = "#E3DCCB"  # trajectory outside the shown lane (time-space diagram), light warm grey
SHADE = "rgba(68, 68, 68, 0.12)"  # detected lane change
DASH = {"car": "solid", "HGV": "dash", "highD": "solid", "provider": "longdash"}
# dash patterns in pt: Plotly's named patterns scale with max(line width, 3 px), i.e. 9 pt dashes in a layout set in
# points, too coarse for thin lines; explicit lengths instead
DASH_PATTERNS = {
    "solid": "solid",
    "dash": "2.4px,1.6px",
    "dot": "0.9px,1.3px",
    "longdash": "4.5px,1.8px",
    "dashdot": "2.4px,1.2px,0.9px,1.2px",
}


def dash(name: str) -> str:
    """Fine dash pattern (pt) for a named style."""
    return DASH_PATTERNS.get(name, name)


def px(pt: float) -> float:
    """Points → layout units (identical: the layout is set in points)."""
    return float(pt)


def lw(pt: float = TRACE_LINE_PT) -> float:
    return px(pt)


def mm(x_mm: float) -> float:
    return x_mm * PT_PER_MM


def sup(text: str, size_pt: float = TICK_PT) -> str:
    """Superscript at full size (Plotly shrinks <sup>/<sub> to 70 %, below the 7 pt minimum)."""
    return f"<sup><span style='font-size:{px(size_pt):.1f}px'>{text}</span></sup>"


def sub(text: str, size_pt: float = TICK_PT) -> str:
    """Subscript at full size (see :func:`sup`)."""
    return f"<sub><span style='font-size:{px(size_pt):.1f}px'>{text}</span></sub>"


def apply(fig: go.Figure, height_mm: float, width_mm: float = TEXTWIDTH_MM, legend: bool = False) -> go.Figure:  # noqa: ARG001
    """Procedia layout in points: size, fonts (8 pt labels, 7 pt ticks), 0.5 pt axes, very light grid, no titles."""
    fig.update_layout(
        width=mm(width_mm), height=mm(height_mm),
        font=dict(family=FONT_FAMILY, size=LABEL_PT, color=TEXT),
        margin=dict(l=0, r=0, t=0, b=0, pad=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="white", showlegend=False, title=None,
        # the Plotly legend is not used (pixel minimums); see :func:`legend`
    )  # fmt: skip
    axis = dict(
        showline=True, mirror=True, linewidth=AXIS_LINE_PT, linecolor=AXES, ticks="outside", tickwidth=AXIS_LINE_PT,
        ticklen=2.5, tickcolor=AXES, showgrid=True, gridcolor=GRID, gridwidth=0.4, zeroline=False, automargin=False,
        title_standoff=2, tickfont=dict(size=TICK_PT, family=FONT_FAMILY, color=TEXT),
        title_font=dict(size=LABEL_PT, family=FONT_FAMILY, color=TEXT),
    )  # fmt: skip
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def box(
    fig: go.Figure,
    k: int,
    left_mm: float,
    bottom_mm: float,
    w_mm: float,
    h_mm: float,
    height_mm: float,
    width_mm: float = TEXTWIDTH_MM,
) -> tuple:
    """Place axis pair ``k`` (1 → x/y, 2 → x2/y2, ...) at an absolute box in mm (origin bottom left); returns the refs."""
    sx = "" if k == 1 else str(k)
    fig.update_layout({f"xaxis{sx}": dict(domain=[left_mm / width_mm, (left_mm + w_mm) / width_mm], anchor=f"y{sx}"),
                       f"yaxis{sx}": dict(domain=[bottom_mm / height_mm, (bottom_mm + h_mm) / height_mm], anchor=f"x{sx}")})  # fmt: skip
    return f"x{sx}", f"y{sx}"


def panel_letters(fig: go.Figure, panels: list, height_mm: float, width_mm: float = TEXTWIDTH_MM) -> None:
    """Bold 8 pt letters ``[(letter, x_mm, y_mm), ...]``, top left corner of the letter at (x_mm, y_mm)."""
    for letter, x_mm, y_mm in panels:
        fig.add_annotation(text=f"<b>({letter})</b>", xref="paper", yref="paper", x=x_mm / width_mm, y=y_mm / height_mm,
                           xanchor="left", yanchor="top", showarrow=False,
                           font=dict(size=LABEL_PT, family=FONT_FAMILY, color=TEXT))  # fmt: skip


def small(text: str, x, y, xref: str, yref: str, size_pt: float = TICK_PT, **kw) -> dict:
    """Annotation keywords for a small in-panel label (7 pt)."""
    return dict(text=text, x=x, y=y, xref=xref, yref=yref, showarrow=False,
                font=dict(size=size_pt, family=FONT_FAMILY, color=kw.pop("color", TEXT)), **kw)  # fmt: skip


def text_mm(label: str, char_mm: float = 1.15, size_pt: float = TICK_PT) -> float:
    """Width of ``label`` in Times at ``size_pt`` (measured with the system font if Pillow finds it, else estimated)."""
    try:
        from PIL import ImageFont

        font = ImageFont.truetype("times.ttf", 100)
        return font.getlength(label) / 100.0 * size_pt / PT_PER_MM
    except Exception:  # noqa: BLE001 - no Pillow or no Times: estimate
        return char_mm * len(label)


def legend(
    fig: go.Figure,
    items: list,
    x_mm: float,
    y_mm: float,
    height_mm: float,
    width_mm: float = TEXTWIDTH_MM,
    k: int = 99,
    sample_mm: float = 5.0,
    gap_mm: float = 3.0,
    char_mm: float = 1.15,
) -> None:
    """Hand-made one-row legend (Plotly's legend has fixed pixel minimums that do not scale to a layout in points).

    ``items``: ``[(label, style), ...]`` with ``style`` = ``{"color", "dash", "width"}`` for a line sample,
    ``{"color", "symbol", "size"}`` for a marker, or ``{"fill"}`` for a filled square. Drawn on a hidden axis pair
    ``k`` that spans the whole figure in mm; ``(x_mm, y_mm)`` is the vertical centre of the row at its left end.
    """
    xa, ya = f"x{k}", f"y{k}"
    fig.update_layout({f"xaxis{k}": dict(domain=[0, 1], range=[0, width_mm], visible=False, fixedrange=True, anchor=ya),
                       f"yaxis{k}": dict(domain=[0, 1], range=[0, height_mm], visible=False, fixedrange=True, anchor=xa)})  # fmt: skip
    x = x_mm
    for label, st in items:
        if "symbol" in st:
            fig.add_trace(go.Scatter(x=[x + sample_mm / 2], y=[y_mm], xaxis=xa, yaxis=ya, mode="markers", showlegend=False,
                                     marker=dict(symbol=st["symbol"], size=st.get("size", MARKER_PT), color=st["color"],
                                                 line=dict(width=0.8, color=st["color"])), hoverinfo="skip"))  # fmt: skip
        elif "fill" in st:
            fig.add_shape(
                type="rect",
                xref=xa,
                yref=ya,
                x0=x + 1.0,
                x1=x + sample_mm - 1.0,
                y0=y_mm - 1.0,
                y1=y_mm + 1.0,
                fillcolor=st["fill"],
                line_width=0,
            )
        else:
            fig.add_trace(go.Scatter(x=[x, x + sample_mm], y=[y_mm, y_mm], xaxis=xa, yaxis=ya, mode="lines", showlegend=False,
                                     line=dict(color=st["color"], dash=dash(st.get("dash", "solid")), width=st.get("width", TRACE_LINE_PT)),
                                     hoverinfo="skip"))  # fmt: skip
        fig.add_annotation(**small(label, x + sample_mm + 0.8, y_mm, xa, ya, xanchor="left", yanchor="middle"))
        x += sample_mm + 0.8 + text_mm(label, char_mm) + gap_mm


def density_color(f: float) -> str:
    """Colour of the sequential density scale at ``f`` in [0, 1] (piecewise linear through :data:`DENSITY`)."""
    stops = np.linspace(0, 1, len(DENSITY))
    rgb = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in DENSITY], dtype=float)
    v = [np.interp(f, stops, rgb[:, j]) for j in range(3)]
    return "#{:02X}{:02X}{:02X}".format(*(int(round(x)) for x in v))


def vector_heatmap(
    fig: go.Figure, xa: str, ya: str, xe: np.ndarray, ye: np.ndarray, z: np.ndarray, zmax: float, levels: int = 12
) -> None:
    """2-D histogram as vector rectangles: ``z[i, j]`` for x-bin i, y-bin j; NaN / 0 cells stay white; ``levels`` colour
    classes (equal steps up to ``zmax``), one filled trace per class."""
    k = np.clip(np.ceil(z / zmax * levels), 0, levels)
    for lev in range(1, levels + 1):
        ii, jj = np.nonzero(k == lev)
        if not len(ii):
            continue
        xs, ys = [], []
        for i, j in zip(ii, jj):
            x0, x1, y0, y1 = xe[i], xe[i + 1], ye[j], ye[j + 1]
            xs += [x0, x1, x1, x0, x0, None]
            ys += [y0, y0, y1, y1, y0, None]
        col = density_color(lev / levels)
        fig.add_trace(go.Scatter(x=xs, y=ys, xaxis=xa, yaxis=ya, mode="lines", fill="toself", fillcolor=col,
                                 line=dict(width=0.15, color=col), showlegend=False, hoverinfo="skip"))  # fmt: skip


def _chrome() -> str | None:
    import os
    import shutil

    from trajlab import env as tl_env

    programs = (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"))  # Windows install locations
    installed = [str(Path(programs[0]) / "Google" / "Chrome" / "Application" / "chrome.exe")] if programs[0] else []
    installed += [str(Path(programs[1]) / "Microsoft" / "Edge" / "Application" / "msedge.exe")] if programs[1] else []
    for c in (tl_env.get("TRAJLAB_CHROME"), *installed, shutil.which("chrome"), shutil.which("google-chrome"),
              shutil.which("chromium")):  # fmt: skip
        if c and Path(c).exists():
            return str(c)
    return None


def _pdf_via_svg(fig: go.Figure, pdf: Path, w: float, h: float) -> bool:
    """Exact vector PDF: kaleido's own PDF goes through Chrome's print with page margins and a shrink-to-fit (≈ 3 %,
    the bottom x titles were cut). Instead: SVG from kaleido (exact), wrapped in HTML with ``@page`` = the figure size and
    zero margins, printed by Chrome headless (fonts embedded). Returns False if no Chrome is found."""
    import re
    import subprocess
    import tempfile

    chrome = _chrome()
    if not chrome:
        return False
    svg = fig.to_image(format="svg", width=w, height=h, scale=1.0).decode("utf-8")
    if "viewBox" not in svg[:500]:
        svg = re.sub(r"<svg ", f'<svg viewBox="0 0 {w:g} {h:g}" ', svg, count=1)
    w_mm, h_mm = w / PT_PER_MM, h / PT_PER_MM
    html = (f"<!doctype html><html><head><meta charset='utf-8'><style>@page {{ size: {w_mm:.3f}mm {h_mm:.3f}mm; margin: 0 }}"
            f" html, body {{ margin: 0; padding: 0 }} svg {{ display: block; width: {w_mm:.3f}mm; height: {h_mm:.3f}mm }}"
            f"</style></head><body>{svg}</body></html>")  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "fig.html"
        src.write_text(html, encoding="utf-8")
        out = Path(tmp) / "fig.pdf"
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={out}",
                        src.as_uri()], capture_output=True, timeout=120)  # fmt: skip
        if not out.exists():
            return False
        pdf.write_bytes(out.read_bytes())
    return True


def save(fig: go.Figure, stem: Path) -> tuple:
    """Vector PDF at the exact physical size (via SVG + Chrome, fallback kaleido) and a 600 dpi PNG preview."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    w, h = fig.layout.width, fig.layout.height
    if not _pdf_via_svg(fig, stem.with_suffix(".pdf"), w, h):
        fig.write_image(str(stem.with_suffix(".pdf")), format="pdf", width=w, height=h, scale=PDF_SCALE)
    fig.write_image(str(stem.with_suffix(".png")), format="png", width=w, height=h, scale=PNG_DPI / 72.0)
    try:  # dpi tag of the preview (Pillow comes with the plots extra)
        from PIL import Image

        with Image.open(stem.with_suffix(".png")) as im:
            im.load()
            im.save(stem.with_suffix(".png"), dpi=(PNG_DPI, PNG_DPI))
    except Exception:  # noqa: BLE001
        pass
    return stem.with_suffix(".pdf"), stem.with_suffix(".png")
