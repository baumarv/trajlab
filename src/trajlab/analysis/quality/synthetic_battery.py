# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Battery of synthetic scenarios with known lanes for evaluating lane assignment (ANT 2027).

Every scenario is a straight 3-lane road (``io.synthetic``) with light
background traffic in all lanes plus *actors* that do the manoeuvre under
test. All vehicles of a scenario drive at the same speed and the actors sit
between the background vehicles, so no two vehicles ever overlap in the
same true lane and the true labels contain no in-lane overtaking. Six
families cover the situations a lane-assignment method has to handle:

=================  =========================================================
``lane_changes``   complete lane changes of 3, 5 and 8 s, left and right
``slow_drift``     lane changes stretched over 60, 90 and 120 s (drifts)
``excursions``     lateral excursions of 1.0, 1.5 and 2.0 m without a change
``aborted``        lane changes aborted before / just after the boundary
``merge``          merges from an auxiliary lane (lane 0) into lane 1
``dense``          dense traffic, vehicles side by side, plus lane changes
=================  =========================================================

Each family is generated for every position-noise level (default 0, 0.05,
0.15 m) and sampling rate (default 10, 25, 30 Hz) with fixed seeds, run
through the pipeline with each method under test and scored with
``lane_metrics`` against the true (intended) lane. ``run_battery`` returns
one row per (family, noise, rate, method) and can write a CSV.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import logging
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from trajlab import conventions as C
from trajlab.config import PipelineConfig
from trajlab.analysis.quality.lane_metrics import evaluate_lanes, in_lane_overtakings
from trajlab.io.synthetic import T0, Excursion, LaneChange, Scenario, Vehicle, _stream, make_scenario
from trajlab.typing import PathLike, TrackFrame

logger = logging.getLogger(__name__)

#: Position-noise standard deviations [m] and sampling rates [Hz] of the default battery.
NOISE_LEVELS = (0.0, 0.05, 0.15)
RATES_HZ = (10.0, 25.0, 30.0)
#: Offset between road ``x`` and ``pos_lon``: the reference line starts 50 m before the road.
POS_LON_OFFSET_M = 50.0
#: Background streams: every lane has one vehicle per ``PERIOD_M``; the lanes are phase-shifted.
PERIOD_M = 160.0
PHASE_M = {0: PERIOD_M / 2, 1: 0.0, 2: PERIOD_M / 3, 3: 2 * PERIOD_M / 3}


def _background(
    road_length: float,
    duration_s: float,
    speed: float,
    period: float = PERIOD_M,
    phases: Mapping[int, float] = PHASE_M,
    lanes: Iterable[int] = (1, 2, 3),
) -> list[Vehicle]:
    """Build the background streams of a scenario.

    Args:
        road_length: Length of the road [m].
        duration_s: Duration of the scenario [s].
        speed: Common speed of all stream vehicles [m/s].
        period: Distance between two vehicles of one stream [m].
        phases: Lane -> offset of the stream within a period [m].
        lanes: Lanes with a stream.

    Returns:
        The stream vehicles; IDs from 100 in steps of 100 per lane.
    """
    vehicles, next_id = [], 100
    for lane in lanes:
        vehicles += _stream(next_id, lane, speed, period, phases[lane], road_length, duration_s)
        next_id += 100
    return vehicles


def _free_slot(lanes: Iterable[int], period: float = PERIOD_M, phases: Mapping[int, float] = PHASE_M) -> float:
    """Find the free slot between the stream vehicles of several lanes.

    Args:
        lanes: Lanes whose streams count.
        period: Distance between two vehicles of one stream [m].
        phases: Lane -> offset of the stream within a period [m].

    Returns:
        The offset within a period [m] that is farthest from the stream vehicles of all ``lanes``.
    """
    grid = np.linspace(0.0, period, 321)
    dist = np.full(grid.shape, np.inf)
    for lane in lanes:
        d = np.abs((grid - phases[lane]) % period)
        dist = np.minimum(dist, np.minimum(d, period - d))
    return float(grid[np.argmax(dist)])


def _actor(
    vid: int,
    lane: int,
    m: int,
    speed: float,
    lanes_used: Iterable[int],
    x_target: float,
    make_manoeuvre: Callable[[float], dict[str, Any]],
    **kwargs: Any,  # Any: further ``Vehicle`` fields
) -> Vehicle:
    """Place an actor ``m`` periods behind the start, in the free slot of ``lanes_used``.

    All vehicles of a family drive at the same speed, so the relative positions at ``t = 0`` hold for ever: the
    actor starts in the slot that is farthest from the stream vehicles of every lane it uses (>= 26 m), and actors
    with different ``m`` are at least one period (160 m) apart.

    Args:
        vid: Vehicle ID.
        lane: Lane at ``t = 0``.
        m: Number of periods behind the start.
        speed: Speed [m/s].
        lanes_used: Lanes the actor drives on.
        x_target: Road position of the manoeuvre [m].
        make_manoeuvre: Receives the time [s] at which the actor passes ``x_target`` and returns the ``Vehicle``
            keyword arguments of the manoeuvre (lane change or excursions).
        **kwargs: Further ``Vehicle`` fields.

    Returns:
        The actor.
    """
    x0 = _free_slot(lanes_used) - m * PERIOD_M
    t_at = (x_target - x0) / speed
    return Vehicle(id=vid, lane=lane, x0=x0, speed=speed, **make_manoeuvre(t_at), **kwargs)


def _lc(target: int, duration: float) -> Callable[[float], dict[str, Any]]:
    """Make the manoeuvre maker of a lane change centred on the passing time.

    Args:
        target: Target lane.
        duration: Duration of the lane change [s].

    Returns:
        A function of the passing time [s] that returns the ``Vehicle`` keyword ``lane_change``.
    """
    return lambda t: {"lane_change": LaneChange(target_lane=target, t_start=t - duration / 2, duration=duration)}


def _exc(amplitude: float, duration: float) -> Callable[[float], dict[str, Any]]:
    """Make the manoeuvre maker of a lateral excursion centred on the passing time.

    Args:
        amplitude: Lateral amplitude [m] (positive to the left).
        duration: Duration of the excursion [s].

    Returns:
        A function of the passing time [s] that returns the ``Vehicle`` keyword ``excursions``.
    """
    return lambda t: {"excursions": [Excursion(amplitude=amplitude, t_start=t - duration / 2, duration=duration)]}


def family_lane_changes(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build complete lane changes of 3, 5 and 8 s, left and right.

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Random seed.

    Returns:
        The scenario and its configuration overrides (none).
    """
    road, dur, v = 1300.0, 60.0, 27.0
    plan = [(1, 2, 3.0), (2, 1, 5.0), (2, 3, 8.0), (3, 2, 3.0), (1, 2, 8.0), (3, 2, 5.0)]
    actors = [_actor(k + 1, src, k, v, (src, dst), 650.0, _lc(dst, d)) for k, (src, dst, d) in enumerate(plan)]
    return make_scenario(actors + _background(road, dur, v), road, dur, fps, noise, seed), {}


def family_slow_drift(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build lane changes stretched over 60, 90 and 120 s (slow drifts).

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Random seed.

    Returns:
        The scenario and its configuration overrides (none).
    """
    road, dur, v = 2600.0, 150.0, 17.0
    plan = [(1, 2, 60.0), (2, 1, 90.0), (3, 2, 120.0)]
    actors = [_actor(k + 1, src, k, v, (src, dst), 1200.0, _lc(dst, d)) for k, (src, dst, d) in enumerate(plan)]
    return make_scenario(actors + _background(road, dur, v), road, dur, fps, noise, seed), {}


def family_excursions(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build lateral excursions of 1.0, 1.5 and 2.0 m without a lane change.

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Random seed.

    Returns:
        The scenario and its configuration overrides (none).
    """
    road, dur, v = 1300.0, 60.0, 27.0
    plan = [(1, 1.0), (2, -1.0), (2, 1.5), (3, -1.5), (1, 2.0), (2, -2.0)]
    actors = [
        _actor(k + 1, lane, k, v, (lane, lane + int(np.sign(amp))), 650.0, _exc(amp, 4.0))
        for k, (lane, amp) in enumerate(plan)
    ]
    return make_scenario(actors + _background(road, dur, v), road, dur, fps, noise, seed), {}


def family_aborted(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build lane changes that turn back: peak 1.5 m (before the boundary at 1.875 m) and 2.2 m (after it).

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Random seed.

    Returns:
        The scenario and its configuration overrides (none).
    """
    road, dur, v = 1300.0, 60.0, 27.0
    plan = [(1, 1.5), (2, -1.5), (2, 2.2), (3, -2.2)]
    actors = [
        _actor(k + 1, lane, k, v, (lane, lane + int(np.sign(amp))), 650.0, _exc(amp, 3.0))
        for k, (lane, amp) in enumerate(plan)
    ]
    return make_scenario(actors + _background(road, dur, v), road, dur, fps, noise, seed), {}


def family_merge(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build merges from an auxiliary lane (lane 0) into lane 1.

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Random seed.

    Returns:
        The scenario and its configuration overrides, which set the auxiliary-lane zone
        (``lanes.auxiliary_lane_zones``, ``pos_lon`` [m]).
    """
    road, dur, v = 1300.0, 60.0, 25.0
    aux = (200.0, 800.0)
    actors = [
        _actor(k + 1, 0, k, v, (0, 1), x_cross, _lc(1, d), x_range=(aux[0], road))
        for k, (x_cross, d) in enumerate(((450.0, 4.0), (600.0, 6.0), (700.0, 3.0)))
    ]
    aux_traffic = _stream(900, 0, v, PERIOD_M, PHASE_M[0], road, dur, x_range=aux)
    zones = [{"lon_start": aux[0] + POS_LON_OFFSET_M, "lon_end": aux[1] + POS_LON_OFFSET_M, "kind": "acceleration"}]
    scenario = make_scenario(actors + aux_traffic + _background(road, dur, v), road, dur, fps, noise, seed)
    return scenario, {"lanes": {"auxiliary_lane_zones": zones}}


def family_dense(fps: float, noise: float, seed: int) -> tuple[Scenario, dict[str, Any]]:
    """Build dense traffic: all three lanes with one vehicle per 30 m, side by side in rows, and two lane changes.

    Args:
        fps: Sampling rate [Hz].
        noise: Position-noise standard deviation [m].
        seed: Random seed.

    Returns:
        The scenario and its configuration overrides (none).
    """
    road, dur, v = 800.0, 40.0, 25.0
    period = 30.0
    phases = {1: 0.0, 2: 0.0, 3: 0.0}
    bg = _background(road, dur, v, period=period, phases=phases)
    actors = [
        Vehicle(id=1, lane=1, x0=-45.0, speed=v, lane_change=LaneChange(target_lane=2, t_start=13.0)),
        Vehicle(id=2, lane=3, x0=-165.0, speed=v, lane_change=LaneChange(target_lane=2, t_start=23.0)),
    ]  # half-way between two rows (15 m from the vehicles ahead and behind)
    return make_scenario(actors + bg, road, dur, fps, noise, seed), {}


#: The six scenario families: name -> builder ``(fps, noise, seed) -> (Scenario, config overrides)``.
FAMILIES: dict[str, Callable[[float, float, int], tuple[Scenario, dict[str, Any]]]] = {
    "lane_changes": family_lane_changes,
    "slow_drift": family_slow_drift,
    "excursions": family_excursions,
    "aborted": family_aborted,
    "merge": family_merge,
    "dense": family_dense,
}


def truth_labels(out: TrackFrame, scenario: Scenario) -> pd.DataFrame:
    """Return the true (intended) lane for every row of a pipeline output.

    Args:
        out: Pipeline output of a battery scenario (``TrackFrame``; uses ``id``, ``datum``).
        scenario: The scenario.

    Returns:
        A frame (not one of the documented schemas) with ``id``, ``datum`` and ``lane_gt`` (-1 for vehicles not
        in the scenario), row-aligned with ``out``.
    """
    vehicles = {v.id: v for v in scenario.vehicles}
    times = out[C.TIME]
    if pd.api.types.is_datetime64_any_dtype(times) and times.dt.tz is not None:
        times = times.dt.tz_convert(None)
    t = (times - T0).dt.total_seconds().to_numpy()
    lane = np.full(len(out), -1, dtype=int)
    ids = out[C.ID].to_numpy()
    for vid in np.unique(ids):
        if vid in vehicles:
            mask = ids == vid
            lane[mask] = vehicles[vid].true_lane(t[mask])
    return pd.DataFrame({C.ID: out[C.ID].to_numpy(), C.TIME: out[C.TIME].to_numpy(), "lane_gt": lane})


def _merge_dicts(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Merge two nested config dicts one level deep.

    Args:
        base: Base configuration (section -> options).
        extra: Overrides; where both define an option, ``extra`` wins.

    Returns:
        A new dict; the sections of ``base`` are copied.
    """
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for section, fields in extra.items():
        if isinstance(fields, dict):
            out.setdefault(section, {}).update(fields)
        else:
            out[section] = fields
    return out


def run_battery(
    methods: Mapping[str, Mapping[str, Any]],
    families: Mapping[str, Callable[[float, float, int], tuple[Scenario, dict[str, Any]]]] | None = None,
    noise_levels: Sequence[float] = NOISE_LEVELS,
    rates_hz: Sequence[float] = RATES_HZ,
    seed: int = 0,
    out_csv: PathLike | None = None,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Run every method on every scenario of the battery and score it.

    Args:
        methods: ``{name: {"config": nested config dict, "label_col": str}}``; ``label_col`` defaults to
            ``lane_fixed``. Example: the per-point GMM baseline is ``{"config": {"lane_change": {"enabled":
            False}}, "label_col": "lane"}``.
        families: ``{name: builder}``; defaults to ``FAMILIES``. A builder takes ``(fps, noise, seed)`` and returns
            ``(Scenario, config dict)``.
        noise_levels: Position-noise standard deviations [m].
        rates_hz: Sampling rates [Hz].
        seed: Base seed; scenario ``i`` uses ``seed + i``.
        out_csv: Optional path of the CSV to write.
        progress: Optional callback receiving one line per run.

    Returns:
        One row per (family, noise_m, rate_hz, method) with ``seed``, the scalar ``evaluate_lanes`` metrics,
        in-lane overtakings (``overtakings``, ``overtakings_per_100_vehicle_km``) and ``runtime_s`` [s].
    """
    from trajlab.processing.pipeline import run_pipeline

    families = families or FAMILIES
    rows = []
    combos = list(itertools.product(families.items(), noise_levels, rates_hz))
    for i, ((family, builder), noise, rate) in enumerate(combos):
        scenario, family_cfg = builder(rate, noise, seed + i)
        for name, spec in methods.items():
            config = PipelineConfig.from_dict(_merge_dicts(family_cfg, spec.get("config", {})))
            label_col = spec.get("label_col", C.LANE_FIXED)
            start = time.perf_counter()
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("ignore")
                out = run_pipeline(scenario.gdf, scenario.ref_line, config)
            runtime = time.perf_counter() - start
            truth = truth_labels(out, scenario)
            metrics = evaluate_lanes(out, truth, est_col=label_col)
            ot = in_lane_overtakings(out, lane_col=label_col)["summary"]
            row = {"family": family, "noise_m": noise, "rate_hz": rate, "method": name, "seed": seed + i}
            row.update({k: v for k, v in metrics.items() if np.isscalar(v)})
            row["overtakings"] = ot["events"]
            row["overtakings_per_100_vehicle_km"] = ot["per_100_vehicle_km"]
            row["runtime_s"] = round(runtime, 2)
            rows.append(row)
            if progress:
                progress(
                    f"{family} noise={noise} rate={rate} {name}: acc={row.get('accuracy', np.nan):.4f} "
                    f"F1={row.get('lc_f1', np.nan):.3f} ({runtime:.1f} s)"
                )
    table = pd.DataFrame(rows)
    if out_csv is not None:
        table.to_csv(out_csv, index=False)
    return table


def truth_overtakings(scenario: Scenario) -> dict[str, Any]:  # Any: counts and rates
    """Count the in-lane overtakings of the true lanes (reference rate; zero for well-designed scenarios).

    Args:
        scenario: The scenario.

    Returns:
        The ``summary`` of ``in_lane_overtakings`` on the true lanes.
    """
    lanes = scenario.truth["lanes"].rename(columns={"lane": "lane_gt", "x": C.POS_LON})
    return in_lane_overtakings(lanes, lane_col="lane_gt")["summary"]
