# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Resampling rules for columns the pipeline does not know."""

import logging

import numpy as np
import pandas as pd
import pytest

import trajlab
from tests.synthetic import T0


def _track() -> pd.DataFrame:
    """One vehicle at 30 Hz, starting 7 ms after a grid point, with unknown extra columns."""
    n = 91
    ns = 7_000_000 + np.round(np.arange(n) * 1e9 / 30).astype(np.int64)
    datum = T0 + pd.to_timedelta(ns, unit="ns")
    seconds = ns / 1e9
    return pd.DataFrame(
        {
            "id": 1,
            "datum": datum,
            "pos_lon": 25.0 * seconds,
            "pos_lat": 1.875,
            "time_sec": seconds,  # float: must follow datum
            "recording_id": np.full(n, 53, dtype=np.int64),  # int: must stay int
            "flag": np.arange(n) % 2 == 0,  # bool: nearest
            "label": np.where(np.arange(n) < 45, "a", "b"),  # string: nearest
        }
    )


def test_unknown_float_is_interpolated_and_matches_datum():
    out = trajlab.resample_to_output_grid(_track(), 10.0)
    expected = (pd.DatetimeIndex(out["datum"]) - T0).total_seconds()
    assert np.abs(out["time_sec"].to_numpy() - expected).max() < 1e-3


def test_unknown_int_bool_string_take_nearest_sample():
    src = _track()
    out = trajlab.resample_to_output_grid(src, 10.0)
    assert out["recording_id"].dtype == np.int64
    assert (out["recording_id"] == 53).all()
    assert out["flag"].dtype == bool
    assert set(out["label"]) <= {"a", "b"}


def test_overrides_win_over_dtype_rule():
    src = _track()
    out = trajlab.resample_to_output_grid(src, 10.0, nearest_columns=["time_sec"], drop_columns=["label"])
    assert "label" not in out.columns
    # Nearest sample: time_sec equals a native sample time, up to half a frame from the grid time.
    native = set(np.round(src["time_sec"], 9))
    assert set(np.round(out["time_sec"], 9)) <= native
    grid = (pd.DatetimeIndex(out["datum"]) - T0).total_seconds()
    assert np.abs(out["time_sec"].to_numpy() - grid).max() > 1e-3


def test_interpolate_override_and_config_fields():
    out = trajlab.resample_to_output_grid(
        _track().assign(level=np.arange(91, dtype=np.int64)), 10.0, interpolate_columns=["level"]
    )
    assert not np.allclose(out["level"], np.round(out["level"]))  # interpolated between samples
    cfg = trajlab.PipelineConfig().resampling
    assert (cfg.interpolate_columns, cfg.nearest_columns, cfg.drop_columns) == ([], [], [])


def test_unknown_columns_are_logged(caplog):
    with caplog.at_level(logging.INFO, logger="trajlab"):
        trajlab.resample_to_output_grid(_track(), 10.0)
    text = caplog.text
    assert "time_sec" in text and "recording_id" in text


def test_interpolating_a_text_column_is_rejected():
    with pytest.raises(ValueError, match="label"):
        trajlab.resample_to_output_grid(_track(), 10.0, interpolate_columns=["label"])
