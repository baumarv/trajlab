# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Synthetic recovery test for longitudinal reconstruction methods (selection rule fixed before the evaluation).

1. **Noise model per dataset** (``fit_noise_model``): white noise ``sigma_white`` plus one coloured component on the
   10-Hz positions, either first-order autoregressive (time constant ``tau``) or band-limited (white noise through a
   second-order Butterworth low-pass at ``fc``; provider-smoothed positions have smooth, low-frequency errors). The
   parameters are fitted to the dataset's position residuals around cubic trends of 1, 2 and 4 s
   (``residual_moments``) in excess of an accepted dataset at the same speed (real motion): for independent
   components the squared residual SD at trend length W is ``sigma_white^2 r_w(W)^2 + sigma_col^2 r_col(W)^2`` with
   response factors ``r`` from simulated unit noise (``response_factors``); non-negative least squares per family
   member, the best member wins. Optional outliers are added from the measured outlier share.
2. **Synthetic followers** (``synthetic_tracks``): 40 s at 5-35 m/s with mild natural acceleration (Ornstein-Uhlenbeck,
   SD 0.1 m/s^2, 3 s) and, on event tracks, one braking event: a **step** (jerk-limited to 0.3 s) or a **ramp** to
   -0.5 ... -4 m/s^2, held 1-5 s; quiet tracks have no event.
3. **Measures per method** (``run_recovery``) on the noisy 10-Hz positions:
   * error of the strongest braking (reconstructed minus true minimum within the event window);
   * error of the braking onset (first instant below half the event's deceleration);
   * false braking: share of 5-s windows of quiet tracks whose reconstructed minimum is below -1 m/s^2;
   * jerk: p95 |jerk| of the reconstruction over p95 |jerk| of the truth on quiet tracks.
4. ``select_method``: the pre-registered rule (admissible if false braking <= max(Montanino & Punzo, 2 %); smallest
   median |error of the strongest braking|; ties below 0.05 m/s^2 go to the simpler method in the given order).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.signal import savgol_filter

from trajlab.processing.kinematics.filters import reconstruct_grid
from trajlab.analysis.quality.degradation import ar1_noise
from trajlab.analysis.quality.noise import _odd
from trajlab.typing import FloatArray

#: Sampling interval of the positions [s].
DT = 0.1
#: Trend lengths of the residual moments [s].
WINDOWS_S = (1.0, 2.0, 4.0)
#: Time constants [s] of the AR(1) noise family.
TAUS_S = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
#: Cut-off frequencies [Hz] of the band-limited noise family (white noise through a 2nd-order Butterworth low-pass).
FCS_HZ = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0)
#: Floor of a standard deviation before dividing by it, and tolerance of the false-braking limit.
EPS = 1e-12


def residual_sd(x: FloatArray, window_s: float, dt: float = DT) -> float:
    """Return the standard deviation of a position series around its cubic Savitzky-Golay trend.

    Args:
        x: Positions [m] on a regular grid.
        window_s: Trend length [s].
        dt: Sampling interval [s].

    Returns:
        The standard deviation [m], half a window trimmed at both ends; NaN for a series shorter than two windows.
    """
    n = _odd(window_s / dt)
    if len(x) < 2 * n:
        return np.nan
    r = x - savgol_filter(x, n, 3)
    return float(np.std(r[n // 2 : -(n // 2)]))


def residual_moments(
    tracks: Sequence[FloatArray], windows: Sequence[float] = WINDOWS_S, dt: float = DT
) -> dict[float, float]:
    """Return the median residual standard deviation over tracks per trend length.

    Args:
        tracks: 10-Hz position arrays [m].
        windows: Trend lengths [s].
        dt: Sampling interval [s].

    Returns:
        Trend length [s] -> median of ``residual_sd`` [m].
    """
    return {w: float(np.nanmedian([residual_sd(x, w, dt) for x in tracks])) for w in windows}


def lowpass_noise(n: int, sigma: float, fc: float, rng: np.random.Generator) -> FloatArray:
    """Draw band-limited Gaussian noise.

    White noise through a zero-phase second-order Butterworth low-pass on 10-Hz samples, scaled to the given
    standard deviation; unlike AR(1) noise it is smooth at short time scales.

    Args:
        n: Number of samples.
        sigma: Standard deviation [m].
        fc: Cut-off frequency [Hz].
        rng: Random generator.

    Returns:
        The ``n`` noise values; zeros when ``sigma`` is not positive.
    """
    from scipy.signal import butter, sosfiltfilt

    if sigma <= 0:
        return np.zeros(n)
    pad = 200
    w = rng.normal(0, 1, n + 2 * pad)
    e = sosfiltfilt(butter(2, fc / (0.5 / DT), output="sos"), w)[pad:-pad]
    return sigma * e / max(float(np.std(e)), EPS)


def noise_component(kind: str, par: float, n: int, rng: np.random.Generator) -> FloatArray:
    """Draw unit-variance noise of one family member.

    Args:
        kind: ``"white"``, ``"ar"`` (AR(1)) or ``"lp"`` (band-limited).
        par: Time constant [s] for ``"ar"``, cut-off frequency [Hz] for ``"lp"``; ignored for ``"white"``.
        n: Number of samples.
        rng: Random generator.

    Returns:
        The ``n`` noise values.

    Raises:
        ValueError: For any other ``kind``.
    """
    if kind == "white":
        return rng.normal(0, 1, n)
    if kind == "ar":
        return ar1_noise(n, DT, 1.0, par, rng)
    if kind == "lp":
        return lowpass_noise(n, 1.0, par, rng)
    raise ValueError(f"unknown noise kind {kind!r}; expected 'white', 'ar' or 'lp'")


def response_factors(
    windows: Sequence[float] = WINDOWS_S, n: int = 400, reps: int = 200, seed: int = 0
) -> dict[tuple[str, float], dict[float, float]]:
    """Simulate the residual standard deviation of unit-variance noise for every family member.

    Args:
        windows: Trend lengths [s].
        n: Samples per simulated series.
        reps: Series per member and trend length (the median is taken).
        seed: Random seed.

    Returns:
        ``{("white", 0.0): {W: r}, ("ar", tau): {...}, ("lp", fc): {...}}`` with the response factor ``r`` per
        trend length ``W`` [s].
    """
    rng = np.random.default_rng(seed)
    members = [("white", 0.0)] + [("ar", t) for t in TAUS_S] + [("lp", f) for f in FCS_HZ]
    return {m: {w: float(np.median([residual_sd(noise_component(m[0], m[1], n, rng), w) for _ in range(reps)])) for w in windows}  # noqa: E501
            for m in members}  # fmt: skip


def fit_noise_model(
    moments: Mapping[float, float],
    factors: Mapping[tuple[str, float], Mapping[float, float]] | None = None,
    reference: Mapping[float, float] | None = None,
) -> dict[str, Any]:  # Any: floats and the member kind (str)
    """Fit white noise plus one coloured member (AR(1) or band-limited) to residual moments.

    Non-negative least squares on the squared moments per coloured member; the member with the smallest relative
    error of the fitted moments wins.

    Args:
        moments: Trend length [s] -> residual standard deviation [m] (``residual_moments``).
        factors: Response factors (``response_factors``); simulated for the trend lengths of ``moments`` when
            None.
        reference: Moments of an accepted dataset in the same speed band, which contain real motion; the fit then
            uses the excess ``m^2 - m_ref^2`` (floored at 0).

    Returns:
        ``sigma_white`` [m], ``kind`` (``"ar"`` or ``"lp"``), ``par`` (time constant [s] or cut-off [Hz]),
        ``sigma_col`` [m] and ``fit_error`` (relative [-]).

    Raises:
        ValueError: If ``factors`` has no coloured member.
    """
    factors = factors or response_factors(tuple(moments))
    ws = sorted(moments)
    y = np.maximum(np.array([moments[w] ** 2 - (reference or {}).get(w, 0.0) ** 2 for w in ws]), 0.0)
    best: dict[str, Any] | None = None
    for m in [k for k in factors if k[0] != "white"]:
        A = np.column_stack([[factors[("white", 0.0)][w] ** 2 for w in ws], [factors[m][w] ** 2 for w in ws]])
        coef, _ = nnls(A, y)
        pred = A @ coef
        err = float(np.sqrt(np.mean((np.sqrt(pred) - np.sqrt(y)) ** 2)) / max(float(np.mean(np.sqrt(y))), 1e-9))
        if best is None or err < best["fit_error"]:
            best = {
                "sigma_white": float(np.sqrt(coef[0])),
                "kind": m[0],
                "par": float(m[1]),
                "sigma_col": float(np.sqrt(coef[1])),
                "fit_error": err,
            }
    if best is None:
        raise ValueError("fit_noise_model: factors has no coloured member ('ar' or 'lp'); nothing to fit")
    return best


def add_noise(x: FloatArray, model: Mapping[str, Any], rng: np.random.Generator) -> FloatArray:
    """Add noise of a fitted model to positions.

    Args:
        x: True positions [m] on the 10-Hz grid.
        model: Noise model as from ``fit_noise_model``, optionally with ``outlier_share`` (per sample) and
            ``outlier_m`` (jump [m], default 0.5).
        rng: Random generator.

    Returns:
        The noisy positions [m].
    """
    n = len(x)
    e = rng.normal(0, model.get("sigma_white", 0.0), n)
    if model.get("sigma_col", 0) > 0:
        e = e + model["sigma_col"] * noise_component(model["kind"], model["par"], n, rng)
    rate = model.get("outlier_share", 0.0)
    if rate > 0:
        k = rng.random(n) < rate
        e[k] += rng.choice([-1, 1], k.sum()) * model.get("outlier_m", 0.5)
    return x + e


def synthetic_tracks(
    n_event: int, n_quiet: int, rng: np.random.Generator, duration_s: float = 40.0
) -> list[dict[str, Any]]:  # Any: arrays and the event dict
    """Generate synthetic follower tracks (see the module description).

    Args:
        n_event: Number of tracks with a braking event (first in the list).
        n_quiet: Number of tracks without an event.
        rng: Random generator.
        duration_s: Track duration [s].

    Returns:
        One dict per track with ``x`` [m], ``v`` [m/s], ``a`` [m/s^2] on the 10-Hz grid and ``event``: None or
        ``kind`` (``"step"`` / ``"ramp"``), ``a_ev`` [m/s^2], ``dur``, ``t_on`` and ``rise`` [s].
    """
    n = int(round(duration_s / DT))
    t = np.arange(n) * DT
    out = []
    for i in range(n_event + n_quiet):
        v0 = rng.uniform(5.0, 35.0)
        a = ar1_noise(n, DT, 0.1, 3.0, rng)
        ev = None
        if i < n_event:
            kind = rng.choice(["step", "ramp"])
            a_ev = -rng.uniform(0.5, 4.0)
            dur = rng.uniform(1.0, 5.0)
            t_on = rng.uniform(15.0, 20.0)
            rise = 0.3 if kind == "step" else dur / 2
            shape = np.clip((t - t_on) / rise, 0, 1) * np.clip((t_on + rise + dur - t) / rise, 0, 1)
            a = a * (1 - shape) + a_ev * shape
            ev = {"kind": str(kind), "a_ev": float(a_ev), "dur": float(dur), "t_on": float(t_on), "rise": float(rise)}
        v = v0 + np.cumsum(a) * DT
        if v.min() < 1.0:  # keep moving: lift the speed profile
            v = v + (1.0 - v.min())
        x = np.cumsum(v) * DT
        out.append({"x": x, "v": v, "a": np.gradient(v, DT), "event": ev})
    return out


def _metrics(tr: Mapping[str, Any], a_rec: FloatArray) -> dict[str, Any]:
    """Compare a reconstructed acceleration with the truth of one synthetic track.

    Args:
        tr: Synthetic track (``synthetic_tracks``).
        a_rec: Reconstructed acceleration on the same grid [m/s^2].

    Returns:
        For a quiet track ``event`` (False), ``false_windows``, ``windows`` and ``jerk_ratio``; for an event track
        ``event`` (True), ``kind``, ``a_ev``, ``dur``, ``err_min`` [m/s^2], ``err_onset`` [s] and ``detected``.
    """
    t = np.arange(len(a_rec)) * DT
    ev = tr["event"]
    a_true = tr["a"]
    if ev is None:
        n5 = int(round(5.0 / DT))
        wins = [a_rec[k : k + n5].min() for k in range(n5, len(a_rec) - 2 * n5, n5)]
        jt = np.quantile(np.abs(np.diff(a_true)) / DT, 0.95)
        jr = np.quantile(np.abs(np.diff(a_rec[50:-50])) / DT, 0.95)
        return {
            "event": False,
            "false_windows": int(np.sum(np.array(wins) < -1.0)),
            "windows": len(wins),
            "jerk_ratio": float(jr / max(jt, 1e-6)),
        }
    w = (t >= ev["t_on"] - 1.0) & (t <= ev["t_on"] + 2 * ev["rise"] + ev["dur"] + 2.0)
    true_min = float(a_true[w].min())
    rec_min = float(a_rec[w].min())
    half = 0.5 * ev["a_ev"]
    on_true = t[w][np.argmax(a_true[w] < half)] if (a_true[w] < half).any() else np.nan
    on_rec = t[w][np.argmax(a_rec[w] < half)] if (a_rec[w] < half).any() else np.nan
    return {"event": True, "kind": ev["kind"], "a_ev": ev["a_ev"], "dur": ev["dur"], "err_min": rec_min - true_min,
            "err_onset": on_rec - on_true, "detected": bool(np.isfinite(on_rec))}  # fmt: skip


def run_recovery(
    methods: Mapping[str, tuple[Literal["mp", "rts", "tv"], Mapping[str, Any]]],
    model: Mapping[str, Any],
    n_event: int = 400,
    n_quiet: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Run every reconstruction method on the same noisy synthetic tracks.

    Every method sees the same truth and the same noise.

    Args:
        methods: Name -> ``(method, params)`` for ``reconstruct_grid``.
        model: Noise model (``fit_noise_model``, see ``add_noise``).
        n_event: Number of event tracks.
        n_quiet: Number of quiet tracks.
        seed: Random seed.

    Returns:
        One row per method and track with ``method``, ``track`` and the measures of ``_metrics``.
    """
    rng = np.random.default_rng(seed)
    tracks = synthetic_tracks(n_event, n_quiet, rng)
    noisy = [add_noise(tr["x"], model, rng) for tr in tracks]
    rows = []
    for name, (method, params) in methods.items():
        for i, (tr, z) in enumerate(zip(tracks, noisy)):
            _, _, a = reconstruct_grid(z, method, DT, **dict(params))
            rows.append({"method": name, "track": i, **_metrics(tr, np.nan_to_num(a))})
    return pd.DataFrame(rows)


def summarise(R: pd.DataFrame) -> pd.DataFrame:
    """Summarise the recovery results per method.

    Args:
        R: Result of ``run_recovery``.

    Returns:
        Indexed by method: ``err_min_abs`` and ``err_min_median`` (median |error| and median error of the
        strongest braking [m/s^2]), ``err_onset_abs`` (median |onset error| [s]), ``detected`` (share),
        ``false_braking`` (share of quiet 5-s windows) and ``jerk_ratio`` (median).
    """
    E, Qt = R[R["event"]], R[~R["event"]]
    s = E.groupby("method").agg(err_min_abs=("err_min", lambda x: float(np.median(np.abs(x)))), err_min_median=("err_min", "median"),  # noqa: E501
                                err_onset_abs=("err_onset", lambda x: float(np.nanmedian(np.abs(x)))), detected=("detected", "mean"))  # fmt: skip  # noqa: E501
    q = Qt.groupby("method").agg(
        false_windows=("false_windows", "sum"), windows=("windows", "sum"), jerk_ratio=("jerk_ratio", "median")
    )
    s["false_braking"] = q["false_windows"] / q["windows"]
    s["jerk_ratio"] = q["jerk_ratio"]
    return s


def select_method(
    summary: pd.DataFrame, order: Sequence[str], baseline: str = "mp", tie: float = 0.05, floor: float = 0.02
) -> tuple[str, str]:
    """Choose a method by the pre-registered rule (see the module description).

    Args:
        summary: Result of ``summarise``.
        order: Methods from simplest to most complex (tie break).
        baseline: Reference method whose false-braking share sets the admissibility limit.
        tie: |Error| difference below which methods tie [m/s^2].
        floor: Minimum admissible false-braking share [-], 0 … 1.

    Returns:
        The chosen method and the reason as text.
    """
    limit = max(float(summary.loc[baseline, "false_braking"]), floor)  # type: ignore[arg-type]  # .loc of one cell is typed as any scalar
    adm = summary[summary["false_braking"] <= limit + EPS]
    if adm.empty:
        return baseline, f"no method with false braking <= {limit:.3f}; baseline kept"
    best = float(adm["err_min_abs"].min())
    ties = [m for m in order if m in adm.index and adm.loc[m, "err_min_abs"] <= best + tie]  # type: ignore[operator]  # .loc of one cell is typed as any scalar
    choice = ties[0]
    return choice, (f"admissible (false braking <= {100 * limit:.1f} %): {list(adm.index)}; best |error| {best:.3f} m/s2; "  # noqa: E501
                    f"within {tie} m/s2: {ties}; chosen {choice}")  # fmt: skip
