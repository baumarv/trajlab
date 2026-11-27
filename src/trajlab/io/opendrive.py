# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Minimal OpenDRIVE (``.xodr``) reader: road reference lines and lane boundaries.

Supported (ASAM OpenDRIVE 1.4-1.6):

* plan view geometries ``line``, ``arc``, ``spiral`` (clothoid, linear curvature), ``poly3`` and ``paramPoly3``
  (``pRange`` ``arcLength`` or ``normalized``); every geometry is sampled on an arc-length grid (polynomial geometries
  are re-parametrised numerically by arc length);
* ``laneOffset`` (cubic in s), lane sections with ``left`` / ``right`` lanes, lane ``width`` records (cubic in the
  distance from the section start plus ``sOffset``) and lane ``type``.

Not supported: elevation, superelevation, lane ``border`` records (lanes defined by borders instead of widths are
skipped with a warning), junction connection semantics (each road is read on its own).

``read_opendrive(path)`` returns one ``Road`` per ``<road>``; ``Road.sample(ds)`` gives the reference line
(s, x, y, hdg) and ``Road.lane_boundaries(ds)`` a long table of lane boundary points in map coordinates with the lane
id, side and type, which ``RoadReference.lane_layout`` projects into any reference frame. Map coordinates are metres;
``s`` is the arc length along the road reference line [m], ``t`` the lateral offset from it [m] (positive to the left),
headings ``hdg`` are in radians.

Reference: ASAM OpenDRIVE 1.6, sections 7 (plan view) and 9 (lanes).
"""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

#: Link of a road to its predecessor or successor: ``(elementType, elementId, contactPoint)``.
RoadLink = tuple[str | None, str | None, str | None]


@dataclass
class Geometry:
    """One plan-view geometry record of a road reference line.

    Attributes:
        s: Start arc length along the road [m].
        x: Start x in map coordinates [m].
        y: Start y in map coordinates [m].
        hdg: Start heading [rad].
        length: Arc length of the geometry [m].
        kind: ``"line"``, ``"arc"``, ``"spiral"``, ``"poly3"`` or ``"paramPoly3"``.
        params: Parameters of the kind: ``curvature`` [1/m] (arc), ``curvStart`` / ``curvEnd`` [1/m] (spiral),
            ``a`` ... ``d`` (poly3), ``aU`` ... ``dV`` and ``pRange`` (paramPoly3). Defaults to an empty dict.
    """

    s: float
    x: float
    y: float
    hdg: float
    length: float
    kind: str
    params: dict[str, Any] = field(default_factory=dict)

    def sample(self, ds: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample the geometry on an arc-length grid.

        Args:
            ds: Maximum step of the grid [m]; the geometry is split into ``ceil(length / ds)`` equal steps.

        Returns:
            Tuple ``(s, x, y, hdg)`` of float arrays at arc lengths ``self.s + [0, ..., length]``: arc length [m], map
            coordinates [m] and heading [rad].

        Raises:
            ValueError: If ``kind`` is not supported.
        """
        n = max(int(math.ceil(self.length / ds)), 1)
        u = np.linspace(0.0, self.length, n + 1)
        c, s0 = math.cos(self.hdg), math.sin(self.hdg)
        p = self.params
        if self.kind == "line":
            x, y, h = self.x + u * c, self.y + u * s0, np.full_like(u, self.hdg)
        elif self.kind == "arc":
            k = p["curvature"]
            h = self.hdg + k * u
            if abs(k) < 1e-12:
                x, y = self.x + u * c, self.y + u * s0
            else:
                x = self.x + (np.sin(h) - s0) / k
                y = self.y - (np.cos(h) - c) / k
        elif self.kind == "spiral":
            c0, c1 = p["curvStart"], p["curvEnd"]
            fine = np.linspace(0.0, self.length, 20 * n + 1)
            hf = self.hdg + c0 * fine + (c1 - c0) * fine**2 / (2 * self.length)
            xf = self.x + _cumtrapz(np.cos(hf), fine)
            yf = self.y + _cumtrapz(np.sin(hf), fine)
            x, y, h = np.interp(u, fine, xf), np.interp(u, fine, yf), np.interp(u, fine, hf)
        elif self.kind in ("poly3", "paramPoly3"):
            if self.kind == "poly3":
                # local u is the coordinate along the start heading; sample it generously and cut at the arc length
                pp = np.linspace(0.0, 1.5 * self.length, 60 * n + 1)
                lu, lv = pp, p["a"] + p["b"] * pp + p["c"] * pp**2 + p["d"] * pp**3
            else:
                pmax = self.length if p.get("pRange", "arcLength") == "arcLength" else 1.0
                pp = np.linspace(0.0, pmax, 60 * n + 1)
                lu = p["aU"] + p["bU"] * pp + p["cU"] * pp**2 + p["dU"] * pp**3
                lv = p["aV"] + p["bV"] * pp + p["cV"] * pp**2 + p["dV"] * pp**3
            arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(lu), np.diff(lv)))]
            if self.kind == "paramPoly3":
                arc = arc * (self.length / arc[-1]) if arc[-1] > 0 else arc  # tolerate rounding of @length
            lu_s, lv_s = np.interp(u, arc, lu), np.interp(u, arc, lv)
            du, dv = np.gradient(lu, pp), np.gradient(lv, pp)
            hl = np.unwrap(np.arctan2(dv, du))
            x = self.x + lu_s * c - lv_s * s0
            y = self.y + lu_s * s0 + lv_s * c
            h = self.hdg + np.interp(u, arc, hl)
        else:
            raise ValueError(f"unsupported geometry {self.kind}")
        return self.s + u, x, y, h


def _cumtrapz(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return the cumulative trapezoidal integral of ``f`` over ``x``, starting with 0 (same length as ``x``)."""
    return np.r_[0.0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))]


@dataclass
class Lane:
    """One lane of a lane section.

    Attributes:
        id: OpenDRIVE lane id (positive left, negative right of the reference line).
        type: OpenDRIVE lane type, e.g. ``"driving"``, ``"shoulder"``; ``"none"`` if missing.
        widths: Width records ``(sOffset, a, b, c, d)``, sorted by ``sOffset``; the width at distance ``ds`` [m] from
            the section start is ``a + b u + c u^2 + d u^3`` with ``u = ds - sOffset`` [m].
    """

    id: int
    type: str
    widths: list[tuple[float, ...]]  # (sOffset, a, b, c, d)

    def width(self, ds: np.ndarray) -> np.ndarray:
        """Return the lane width [m] at distances ``ds`` [m] from the section start (0 without width records).

        Each distance uses the last width record starting at or before it (the first record before the first
        ``sOffset``); negative widths are clipped to 0.

        Args:
            ds: Distances from the start of the lane section [m].

        Returns:
            The lane width at each distance [m], same shape as ``ds``.
        """
        w = np.zeros_like(ds, dtype=float)
        if not self.widths:
            return w
        offs = np.array([r[0] for r in self.widths])
        idx = np.clip(np.searchsorted(offs, ds, side="right") - 1, 0, len(offs) - 1)
        for i, (so, a, b, c, d) in enumerate(self.widths):
            m = idx == i
            u = ds[m] - so
            w[m] = a + b * u + c * u**2 + d * u**3
        return np.maximum(w, 0.0)


@dataclass
class LaneSection:
    """A lane section of a road.

    Attributes:
        s: Start arc length of the section along the road [m].
        left: Lanes left of the reference line (positive ids).
        right: Lanes right of the reference line (negative ids).
    """

    s: float
    left: list[Lane]
    right: list[Lane]


@dataclass
class Road:
    """One OpenDRIVE road: plan view, lane offset and lane sections.

    Attributes:
        id: Road id.
        name: Road name (empty if missing).
        length: Road length [m].
        junction: Junction id (``"-1"`` outside junctions).
        geometries: Plan-view geometries, sorted by ``s``.
        offsets: Lane offset records ``(s, a, b, c, d)`` (cubic in ``s - s0`` [m]), sorted.
        sections: Lane sections, sorted by ``s``.
        predecessor: Link to the predecessor ``(elementType, elementId, contactPoint)``. Defaults to None.
        successor: Link to the successor, as ``predecessor``. Defaults to None.
    """

    id: str
    name: str
    length: float
    junction: str
    geometries: list[Geometry]
    offsets: list[tuple[float, ...]]  # (s, a, b, c, d)
    sections: list[LaneSection]
    predecessor: RoadLink | None = None
    successor: RoadLink | None = None

    def sample(self, ds: float = 0.5) -> pd.DataFrame:
        """Sample the reference line of the whole road.

        Args:
            ds: Maximum step of the arc-length grid [m] per geometry.

        Returns:
            DataFrame with ``s`` [m], ``x``, ``y`` [m] and ``hdg`` [rad]; duplicate arc lengths at the joints of two
            geometries are dropped.
        """
        parts = [np.column_stack(g.sample(ds)) for g in self.geometries]
        a = np.vstack(parts)
        a = a[np.r_[True, np.diff(a[:, 0]) > 1e-9]]
        return pd.DataFrame(a, columns=["s", "x", "y", "hdg"])

    def lane_offset(self, s: np.ndarray) -> np.ndarray:
        """Return the lane offset [m] (shift of the lane reference from the road reference line) at arc lengths ``s``.

        Args:
            s: Arc lengths along the road [m].

        Returns:
            Float array like ``s``; 0 without ``laneOffset`` records.
        """
        out = np.zeros_like(s, dtype=float)
        if not self.offsets:
            return out
        so = np.array([r[0] for r in self.offsets])
        idx = np.clip(np.searchsorted(so, s, side="right") - 1, 0, len(so) - 1)
        for i, (s0, a, b, c, d) in enumerate(self.offsets):
            m = idx == i
            u = s[m] - s0
            out[m] = a + b * u + c * u**2 + d * u**3
        return out

    def lane_boundaries(self, ds: float = 0.5, types: Iterable[str] | None = None) -> pd.DataFrame:
        """Return the lane boundary points of the road as a long table.

        Args:
            ds: Maximum step of the arc-length grid [m].
            types: Lane types to include (e.g. ``("driving", "entry")``); None: all lanes. Lanes of other types still
                count for the offsets of the lanes outside them.

        Returns:
            DataFrame with ``road``, ``section``, ``lane``, ``side`` (+1 left, -1 right), ``type``, ``s`` [m],
            ``t_inner``, ``t_outer`` [m] (lateral offsets from the reference line, positive left), ``width`` [m] and
            the map coordinates ``x_inner``, ``y_inner``, ``x_outer``, ``y_outer``, ``x_centre``, ``y_centre`` [m];
            empty if no lane matches.
        """
        ref = self.sample(ds)
        s = ref["s"].to_numpy()
        off = self.lane_offset(s)
        nx, ny = -np.sin(ref["hdg"].to_numpy()), np.cos(ref["hdg"].to_numpy())
        rows = []
        bounds = [sec.s for sec in self.sections] + [self.length + 1e-6]
        for k, sec in enumerate(self.sections):
            m = (s >= sec.s - 1e-9) & (s < bounds[k + 1])
            if not m.any():
                continue
            d_sec = s[m] - sec.s
            for side, lanes in (
                (1, sorted(sec.left, key=lambda ln: ln.id)),
                (-1, sorted(sec.right, key=lambda ln: -ln.id)),
            ):
                t = off[m].copy()
                for ln in lanes:
                    w = ln.width(d_sec)
                    t_out = t + side * w
                    if types is None or ln.type in types:
                        tc = 0.5 * (t + t_out)
                        rows.append(pd.DataFrame({"road": self.id, "section": k, "lane": ln.id, "side": side, "type": ln.type,  # noqa: E501
                                                  "s": s[m], "t_inner": t, "t_outer": t_out, "width": w,
                                                  "x_inner": ref["x"].to_numpy()[m] + t * nx[m], "y_inner": ref["y"].to_numpy()[m] + t * ny[m],  # noqa: E501
                                                  "x_outer": ref["x"].to_numpy()[m] + t_out * nx[m], "y_outer": ref["y"].to_numpy()[m] + t_out * ny[m],  # noqa: E501
                                                  "x_centre": ref["x"].to_numpy()[m] + tc * nx[m], "y_centre": ref["y"].to_numpy()[m] + tc * ny[m]}))  # fmt: skip  # noqa: E501
                    t = t_out
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _floats(el: ET.Element, names: Iterable[str]) -> dict[str, float]:
    """Return the attributes ``names`` of an XML element as floats (0.0 where missing)."""
    return {n: float(el.get(n, 0.0)) for n in names}


def read_opendrive(path: Path | str) -> dict[str, Road]:
    """Read the roads of an OpenDRIVE file.

    An XML namespace is dropped; unsupported plan-view geometries are skipped with a warning, as are (with a
    warning) lanes defined by ``border`` records instead of widths, which get no width.

    Args:
        path: The ``.xodr`` file.

    Returns:
        Dict road id -> ``Road``.
    """
    root = ET.parse(path).getroot()
    for el in root.iter():  # drop an XML namespace (e.g. xmlns="http://www.opendrive.org")
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    roads = {}
    for r in root.iter("road"):
        geoms = []
        for g in cast(ET.Element, r.find("planView")).iter("geometry"):
            child = list(g)[0]
            kind = child.tag
            if kind == "line":
                params: dict[str, Any] = {}
            elif kind == "arc":
                params = _floats(child, ["curvature"])
            elif kind == "spiral":
                params = _floats(child, ["curvStart", "curvEnd"])
            elif kind == "poly3":
                params = _floats(child, ["a", "b", "c", "d"])
            elif kind == "paramPoly3":
                params = _floats(child, ["aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV"])
                # the only string parameter; mypy narrowed params to the dict[str, float] of _floats
                params["pRange"] = child.get("pRange", "arcLength")  # type: ignore[assignment,arg-type]
            else:
                warnings.warn(f"road {r.get('id')}: geometry {kind} skipped", stacklevel=2)
                continue
            geoms.append(
                Geometry(
                    float(cast(str, g.get("s"))),
                    float(cast(str, g.get("x"))),
                    float(cast(str, g.get("y"))),
                    float(cast(str, g.get("hdg"))),
                    float(cast(str, g.get("length"))),
                    kind,
                    params,
                )
            )
        lanes_el = cast(ET.Element, r.find("lanes"))
        offsets = [tuple(float(o.get(k, 0.0)) for k in ("s", "a", "b", "c", "d")) for o in lanes_el.iter("laneOffset")]
        sections = []
        for sec in lanes_el.iter("laneSection"):
            sides = {}
            for side in ("left", "right"):
                side_el = sec.find(side)
                lst = []
                if side_el is not None:
                    for ln in side_el.iter("lane"):
                        ws = [
                            tuple(float(w.get(k, 0.0)) for k in ("sOffset", "a", "b", "c", "d"))
                            for w in ln.iter("width")
                        ]
                        if not ws and list(ln.iter("border")):
                            warnings.warn(
                                f"road {r.get('id')} lane {ln.get('id')}: border records not supported", stacklevel=2
                            )
                        lst.append(Lane(int(cast(str, ln.get("id"))), ln.get("type", "none"), sorted(ws)))
                sides[side] = lst
            sections.append(LaneSection(float(cast(str, sec.get("s"))), sides["left"], sides["right"]))
        link = r.find("link")

        def _lk(tag: str) -> RoadLink | None:
            """Return the ``(elementType, elementId, contactPoint)`` of a link child of the road, or None."""
            el = link.find(tag) if link is not None else None
            return (el.get("elementType"), el.get("elementId"), el.get("contactPoint")) if el is not None else None

        roads[cast(str, r.get("id"))] = Road(cast(str, r.get("id")), r.get("name", ""), float(cast(str, r.get("length"))), r.get("junction", "-1"), sorted(geoms, key=lambda g: g.s),  # noqa: E501
                                             sorted(offsets), sorted(sections, key=lambda x: x.s), _lk("predecessor"), _lk("successor"))  # fmt: skip  # noqa: E501
    return roads


def lane_boundaries(roads: Mapping[str, Road], ds: float = 0.5, types: Iterable[str] | None = None) -> pd.DataFrame:
    """Return ``Road.lane_boundaries`` of all roads in one table.

    Args:
        roads: Roads as returned by ``read_opendrive``.
        ds: Maximum step of the arc-length grid [m].
        types: Lane types to include; None: all lanes.

    Returns:
        The concatenated tables (see ``Road.lane_boundaries``); empty if no road has a matching lane.
    """
    parts = [r.lane_boundaries(ds, types) for r in roads.values()]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
