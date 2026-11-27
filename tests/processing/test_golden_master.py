# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Golden-master tests: freeze the current pipeline output on the synthetic example.

These tests do not judge whether the output is *right*; they make every
change in the output visible. A fix that changes the output is expected to change
the golden files. Review the printed diff summary, then regenerate the files
with ``pytest --update-golden`` and commit them together with the fix.

Cases:

* ``example_east`` / ``example_west``: default ``PipelineConfig`` per direction of
  ``trajlab.examples.synthetic_motorway()``.
* ``example_east_stitch_impute``: ``enable_stitching=True,
  enable_imputation=True`` on the eastbound direction.
* ``example_east_lane_changes`` / ``example_west_lane_changes``:
  ``detect_lane_changes`` on the default outputs.

Versions: the golden files are binding in the recorded environment
(``golden/VERSIONS.json``). Python counts as equal at the same major.minor
version (3.14.x); the libraries are compared at their exact version string.
On a difference the tests skip, unless ``TRAJLAB_GOLDEN_STRICT=1`` (set in CI):
then they warn and compare, and any skip of the golden master is a failure.
"""

import json
from trajlab import env as tl_env
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import trajlab
from tests.conftest import run_pipeline_quietly

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"
VERSIONS_FILE = GOLDEN_DIR / "VERSIONS.json"
ATOL = 1e-6
KEY_COLS = ["id", "datum"]
TRACKED_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "shapely", "geopandas"]
#: Under ``TRAJLAB_GOLDEN_STRICT=1`` (CI) a version difference does not skip, and any skip of the golden master fails.
STRICT = tl_env.get("TRAJLAB_GOLDEN_STRICT") == "1"


def comparable(name: str, ver: str | None) -> str | None:
    """Returns the part of a recorded / installed version that has to match: major.minor for Python, else all."""
    if name == "python" and ver is not None:
        return ".".join(ver.split(".")[:2])
    return ver


def skip_or_fail(reason: str) -> None:
    """Skips a golden-master test, or fails it under ``TRAJLAB_GOLDEN_STRICT=1`` (a skip must not pass in CI)."""
    if STRICT:
        pytest.fail(f"TRAJLAB_GOLDEN_STRICT=1: the golden master must not be skipped ({reason})", pytrace=False)
    pytest.skip(reason)


def installed_versions() -> dict:
    """Returns the Python version and the versions of the numerically relevant packages."""
    versions = {"python": ".".join(map(str, sys.version_info[:3]))}
    versions.update({pkg: version(pkg) for pkg in TRACKED_PACKAGES})
    return versions


@pytest.fixture(scope="module", autouse=True)
def golden_versions(update_golden):
    """Records the library versions on update, and warns when they differ on compare.

    The golden files depend on numerical details of these libraries (GMM
    fits, KMeans, spline fits), so a version change can shift results
    without any code change. That is worth a warning, not a failure.
    """
    current = installed_versions()
    if update_golden:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        VERSIONS_FILE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        return
    if not VERSIONS_FILE.exists():
        warnings.warn(f"{VERSIONS_FILE.name} is missing; run pytest --update-golden", UserWarning)
        return
    recorded = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    differing = {
        k: (recorded.get(k), v) for k, v in current.items() if comparable(k, recorded.get(k)) != comparable(k, v)
    }
    if differing:
        details = ", ".join(f"{k}: golden {old} vs installed {new}" for k, (old, new) in differing.items())
        if STRICT:  # compare anyway; a real difference fails in check_golden
            warnings.warn(f"golden files were created with other library versions ({details})", UserWarning)
        else:
            # GMM fits, KMeans and spline fits differ in the last digits between library versions; the golden
            # master is only binding in the recorded environment (set TRAJLAB_GOLDEN_STRICT=1 to compare anyway)
            pytest.skip(f"golden files were created with other library versions ({details})")


def to_storable(df: pd.DataFrame) -> pd.DataFrame:
    """Converts a pipeline result into a plain DataFrame that parquet can hold.

    The geometry column is dropped. ``utm_x``/``utm_y`` are kept, and derived
    from the geometry if they are missing.

    Args:
        df: Pipeline output (GeoDataFrame or DataFrame).

    Returns:
        A plain ``pandas.DataFrame`` with a fresh RangeIndex.
    """
    out = pd.DataFrame(df).copy()
    out.attrs = {}  # run metadata (timestamps, timings) is not part of the golden master
    if "geometry" in out.columns:
        geom = out["geometry"]
        if "utm_x" not in out.columns:
            out["utm_x"] = [g.x if g is not None and not g.is_empty else np.nan for g in geom]
        if "utm_y" not in out.columns:
            out["utm_y"] = [g.y if g is not None and not g.is_empty else np.nan for g in geom]
        out = out.drop(columns=["geometry"])
    return out.reset_index(drop=True)


def _is_datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _column_diff(a: pd.Series, e: pd.Series) -> tuple:
    """Compares two aligned columns.

    Returns:
        A 2-tuple ``(n_changed, max_abs_diff)``. ``max_abs_diff`` is in the
        column's unit (seconds for datetimes) and ``nan`` for non-numeric
        columns.
    """
    a = a.reset_index(drop=True)
    e = e.reset_index(drop=True)
    if _is_datetime(a) and _is_datetime(e):
        a_ns = a.astype("datetime64[ns]").astype("int64").to_numpy().astype(float)
        e_ns = e.astype("datetime64[ns]").astype("int64").to_numpy().astype(float)
        a_ns[a.isna().to_numpy()] = np.nan
        e_ns[e.isna().to_numpy()] = np.nan
        a_num, e_num, scale = a_ns, e_ns, 1e-9
    elif _is_numeric(a) and _is_numeric(e):
        a_num = a.to_numpy(dtype=float, na_value=np.nan)
        e_num = e.to_numpy(dtype=float, na_value=np.nan)
        scale = 1.0
    else:
        a_obj = a.astype(object)
        e_obj = e.astype(object)
        both_na = a_obj.isna() & e_obj.isna()
        changed = ~(both_na | (a_obj == e_obj).fillna(False).astype(bool))
        return int(changed.sum()), np.nan

    # ATOL is in the column's unit (seconds for datetimes); a_num/e_num are
    # in nanoseconds for datetimes, hence the division by scale.
    equal = np.isclose(a_num, e_num, rtol=0.0, atol=ATOL / scale, equal_nan=True)
    changed = ~equal
    diffs = np.abs(a_num - e_num)[changed]
    diffs = diffs[~np.isnan(diffs)]
    max_diff = float(diffs.max()) * scale if len(diffs) else (np.inf if changed.any() else 0.0)
    return int(changed.sum()), max_diff


def compare_frames(actual: pd.DataFrame, expected: pd.DataFrame) -> list:
    """Compares a result with its golden file.

    Rows are aligned on ``(id, datum)`` when that key is unique in both
    frames, otherwise by position.

    Args:
        actual: Freshly computed (storable) result.
        expected: Stored golden result.

    Returns:
        List of human-readable lines describing the differences; empty if
        the frames match (same rows, same columns, numeric values within
        ``ATOL``).
    """
    lines = []
    if len(actual) != len(expected):
        lines.append(f"row count: actual={len(actual)} expected={len(expected)}")
    added = [c for c in actual.columns if c not in expected.columns]
    removed = [c for c in expected.columns if c not in actual.columns]
    if added:
        lines.append(f"added columns: {added}")
    if removed:
        lines.append(f"removed columns: {removed}")

    common = [c for c in expected.columns if c in actual.columns]
    keyed = (
        all(k in common for k in KEY_COLS)
        and not actual.duplicated(KEY_COLS).any()
        and not expected.duplicated(KEY_COLS).any()
    )
    if keyed:
        a_idx = actual.set_index(KEY_COLS)
        e_idx = expected.set_index(KEY_COLS)
        shared = a_idx.index.intersection(e_idx.index)
        only_a = len(a_idx.index.difference(e_idx.index))
        only_e = len(e_idx.index.difference(a_idx.index))
        if only_a or only_e:
            lines.append(f"rows (by id, datum): only in actual={only_a}, only in expected={only_e}")
        a_al = a_idx.loc[shared]
        e_al = e_idx.loc[shared]
        if not a_al.index.equals(e_al.index):
            e_al = e_al.reindex(a_al.index)
        value_cols = [c for c in common if c not in KEY_COLS]
        order_changed = len(actual) == len(expected) and not (
            actual[KEY_COLS].reset_index(drop=True).equals(expected[KEY_COLS].reset_index(drop=True))
        )
        if order_changed and not (only_a or only_e):
            lines.append("row order changed (same (id, datum) keys)")
    else:
        n = min(len(actual), len(expected))
        a_al = actual.iloc[:n]
        e_al = expected.iloc[:n]
        value_cols = common

    n_rows = len(a_al)
    col_lines = []
    for col in value_cols:
        n_changed, max_diff = _column_diff(a_al[col], e_al[col])
        if n_changed:
            share = n_changed / n_rows if n_rows else 0.0
            diff_txt = "" if np.isnan(max_diff) else f", max |diff|={max_diff:.6g}"
            col_lines.append(f"  {col}: {share:.1%} changed ({n_changed}/{n_rows}){diff_txt}")
    if col_lines:
        lines.append(f"changed columns ({len(col_lines)} of {len(value_cols)} compared):")
        lines.extend(col_lines)
    return lines


def check_golden(name: str, result: pd.DataFrame, update: bool) -> None:
    """Compares ``result`` with ``tests/golden/<name>.parquet`` or rewrites it.

    Args:
        name: Case name (file stem).
        result: Freshly computed result.
        update: Rewrite the golden file instead of comparing.
    """
    path = GOLDEN_DIR / f"{name}.parquet"
    actual = to_storable(result)
    if update:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        actual.to_parquet(path, index=False, compression="zstd", compression_level=19)
        skip_or_fail(f"golden file rewritten: {path.name} ({len(actual)} rows)")
    if not path.exists():
        pytest.fail(f"golden file {path} is missing; create it with: pytest --update-golden")

    expected = pd.read_parquet(path)
    diff = compare_frames(actual, expected)
    if diff:
        summary = "\n".join(diff)
        print(f"\nGolden master '{name}' differs:\n{summary}")
        pytest.fail(f"golden master '{name}' differs:\n{summary}", pytrace=False)


@pytest.fixture(scope="module")
def example_stitch_impute_output(example_raw, example_ref_lines):
    """Eastbound output with stitching and imputation enabled."""
    config = trajlab.PipelineConfig(enable_stitching=True, enable_imputation=True)
    return run_pipeline_quietly(example_raw[example_raw["orientation"] > 0], example_ref_lines[0], config)


@pytest.mark.parametrize("direction", ["east", "west"])
def test_golden_default(direction, example_default_outputs, update_golden):
    """Default pipeline output on the synthetic example matches the golden file."""
    check_golden(f"example_{direction}", example_default_outputs[direction], update_golden)


def test_golden_stitch_impute(example_stitch_impute_output, update_golden):
    """Stitching + imputation output on the eastbound example matches the golden file."""
    check_golden("example_east_stitch_impute", example_stitch_impute_output, update_golden)


@pytest.mark.parametrize("direction", ["east", "west"])
def test_golden_lane_changes(direction, example_default_outputs, update_golden):
    """``detect_lane_changes`` on the default output matches the golden file."""
    lane_changes = trajlab.detect_lane_changes(example_default_outputs[direction])
    check_golden(f"example_{direction}_lane_changes", lane_changes, update_golden)


def test_compare_frames_reports_differences():
    """The diff summary names row counts, column changes and value changes."""
    expected = pd.DataFrame(
        {
            "id": [1, 1, 2],
            "datum": pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 00:00:01", "2024-01-01 00:00:00"]),
            "x": [1.0, 2.0, 3.0],
            "old": ["a", "b", "c"],
        }
    )
    actual = expected.drop(columns=["old"]).assign(new=1)
    actual.loc[1, "x"] = 2.5
    lines = compare_frames(actual, expected)
    text = "\n".join(lines)
    assert "added columns: ['new']" in text
    assert "removed columns: ['old']" in text
    assert "x: 33.3% changed (1/3), max |diff|=0.5" in text

    assert compare_frames(expected, expected.copy()) == []
    assert any("row count" in line for line in compare_frames(expected.iloc[:2], expected))


def test_version_guard_compares_python_minor_only(monkeypatch):
    """Python 3.14.x counts as equal; library versions stay exact; under strict mode a skip fails."""
    assert comparable("python", "3.14.7") == comparable("python", "3.14.8") == "3.14"
    assert comparable("python", "3.14.7") != comparable("python", "3.15.0")
    assert comparable("numpy", "2.5.3") != comparable("numpy", "2.5.4")
    monkeypatch.setattr(sys.modules[__name__], "STRICT", True)
    with pytest.raises(pytest.fail.Exception, match="must not be skipped"):
        skip_or_fail("reason")
    monkeypatch.setattr(sys.modules[__name__], "STRICT", False)
    with pytest.raises(pytest.skip.Exception):
        skip_or_fail("reason")
