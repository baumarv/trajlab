# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Shared helpers of the ANT 2027 paper scripts: paths, site configs, Markdown/LaTeX tables.

Paths
-----
* ``RESULTS`` / ``FIGURES``: outputs of the reproduction, under ``TRAJLAB_PAPER_OUT`` (default
  ``outputs/ant2027`` in the repository); fixed inputs (``../inputs/``: stitching stages, reference-line tolerance,
  highD aggregates) are copied there on first use, so the steps read them as before. The full highD aggregates
  (``../inputs/private/``) are used when present and ``TRAJLAB_HIGHD_PUBLIC`` is not ``1``.
* ``CACHE``: per-direction pipeline outputs (``TRAJLAB_PAPER_CACHE``, default ``<TRAJLAB_DATA_ROOT>/cache/ant2027``; local
  only, never committed).
* Raw data: ``TRAJLAB_SITE1_RAW_DIR`` and ``TRAJLAB_SITE2_RAW_DIR`` (see ``recordings.py``); no default.
"""

from trajlab import env as tl_env
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent
ROOT = APP.parents[1]

import pandas as pd  # noqa: E402

import trajlab  # noqa: E402

OUT = Path(tl_env.get("TRAJLAB_PAPER_OUT", ROOT / "outputs" / "ant2027"))
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
INPUTS = APP / "inputs"
REFERENCE = APP / "expected"
_DATA_ROOT = tl_env.get("TRAJLAB_DATA_ROOT")
CACHE_ROOT = Path(
    tl_env.get("TRAJLAB_PAPER_CACHE") or (Path(_DATA_ROOT) / "cache" / "ant2027" if _DATA_ROOT else OUT / "cache")
)

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
_PRIVATE = INPUTS / "private"
for _f in INPUTS.glob("*"):
    if _f.is_file() and not (RESULTS / _f.name).exists():
        _full = _PRIVATE / _f.name
        use_full = _full.exists() and tl_env.get("TRAJLAB_HIGHD_PUBLIC") != "1"
        shutil.copy(_full if use_full else _f, RESULTS / _f.name)


# Library defaults with which the ANT 2027 numbers were computed, for the options whose library defaults changed later
# (Step 5 method, damped conflict resolution, minimum auxiliary-lane zone, robust view reading, track-end cut): every
# configuration of the paper scripts is built on top of them, so the paper results stay reproducible whatever the
# current library defaults are.
V3_LIBRARY_DEFAULTS = {
    "perspective": {"view_robust_reading": False},
    "kinematics": {"mp": {"trim_track_ends_sec": None}},
    "lanes": {"assignment_method": "heuristic", "hmm": {"conflict_damping": False, "min_aux_zone_m": 0.0}},
}


def _deep_merge(base: dict, extra: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in extra.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config_from(data: dict) -> "trajlab.PipelineConfig":
    """``PipelineConfig.from_dict`` on top of the library defaults of the paper numbers (``V3_LIBRARY_DEFAULTS``)."""
    return trajlab.PipelineConfig.from_dict(_deep_merge(V3_LIBRARY_DEFAULTS, data))


def site_config(name: str, **overrides) -> "trajlab.PipelineConfig":
    """Loads the package site file ``<name>`` (if present; its ``pipeline`` part) and applies nested section overrides.

    Args:
        name: Package site file name, e.g. ``"a43"``.
        **overrides: ``section=dict(field=value)`` merged into the site dict.
    """
    from trajlab.config import list_sites, site_pipeline_config

    data = site_pipeline_config(name) if name in list_sites() else {}
    for section, fields in overrides.items():
        data.setdefault(section, {}).update(fields)
    return config_from(data)


def config_for(site: str, n_lanes: int, **overrides) -> "trajlab.PipelineConfig":
    """Site config if one exists, else defaults with ``n_main_lanes``; plus overrides."""
    if site is not None:
        return site_config(site, **overrides)
    overrides.setdefault("lanes", {})
    overrides["lanes"] = {"n_main_lanes": n_lanes, **overrides["lanes"]}
    return site_config("__none__", **overrides)


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    """Plain Markdown table (no ``tabulate`` dependency)."""

    def fmt(v):
        return floatfmt.format(v) if isinstance(v, float) else str(v)

    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines) + "\n"


def to_latex(df: pd.DataFrame, caption: str, label: str, floatfmt: str = "{:.3g}") -> str:
    """``booktabs`` LaTeX table without the jinja2 dependency of ``DataFrame.to_latex``."""

    def esc(s):
        return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    def fmt(v):
        return floatfmt.format(v) if isinstance(v, float) else esc(v)

    cols = [esc(df.index.name or "")] + [esc(c) for c in df.columns]
    body = [" & ".join([esc(idx)] + [fmt(v) for v in row]) + r" \\" for idx, row in df.iterrows()]
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{l" + "r" * len(df.columns) + "}",
            r"\toprule",
            " & ".join(cols) + r" \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def raw_reader():
    """Return the reader of the raw drone recordings.

    The reader is not part of the published package; it comes with the recordings, which are available on request,
    subject to the data owners' consent.

    Returns:
        The reader function (path, ``ref_date``, ``cache_dir``) -> GeoDataFrame, named by the private name mapping
        (``"reader": "module:function"``).

    Raises:
        SystemExit: If the reader or the mapping is not installed.
    """
    import importlib

    from recordings import names

    module, func = names()["reader"].split(":")
    try:
        return getattr(importlib.import_module(module), func)
    except (ImportError, AttributeError) as exc:
        raise SystemExit(
            "The reader of the raw drone recordings is not part of the published trajlab package; it is provided "
            "together with the recordings (available on request, subject to the data owners' consent)."
        ) from exc
