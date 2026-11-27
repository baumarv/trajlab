# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Pipeline configuration: one small settings group per step.

``PipelineConfig`` bundles one settings object ("section") per pipeline
step, e.g. ``config.kinematics.poly_order`` or ``config.lanes.n_main_lanes``.
Grouping the settings by step makes it visible which parameter belongs to
which step and keeps each group short. The section classes are defined one
module per step in ``trajlab.config._sections`` and re-exported here.

The older flat names (``enable_lanes``, ``poly_order``, ``gmm_lon_step``,
...) still work, both as constructor keywords (``PipelineConfig(poly_order=3)``)
and as attributes (``config.poly_order``); they read and write the nested
field. Flat names that are used by other projects
(``EXTERNALLY_USED_FLAT_NAMES``) are silent aliases; the others emit a
``DeprecationWarning``. ``to_dict``/``from_dict`` and ``to_json``/``from_json``
save and restore a configuration.

Conventions of the settings: road-related coordinates, ``pos_lon`` [m] along the direction of travel and
``pos_lat`` [m] to the left of it; lane 0 = auxiliary or ramp lane, 1 = rightmost main lane, -1 = not assigned.
The ``Attributes`` sections of the section classes are the source of the generated configuration reference
(``trajlab.config.schema``), so every field is documented there with unit and default.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

# The allowed values, the zones, ``lanes_at`` and the nested sections are only re-exported here: they are importable
# from ``trajlab.config.pipeline`` as before and listed in ``trajlab.config.__all__``.
from trajlab.config._sections.alignment import AlignmentConfig
from trajlab.config._sections.kinematics import KINEMATICS_METHODS, KinematicsConfig, MontaninoPunzoConfig  # noqa: F401
from trajlab.config._sections.lane_change import LaneChangeConfig
from trajlab.config._sections.lanes import AUX_LANE_ZONE_KINDS, GMM_MODELS, LANE_ASSIGNMENT_METHODS  # noqa: F401
from trajlab.config._sections.lanes import AuxLaneZone, HmmConfig, LaneCountZone, LanesConfig, lanes_at  # noqa: F401
from trajlab.config._sections.perspective import JOINT_OFFSET_SCOPES, PERSPECTIVE_CORRECTIONS  # noqa: F401
from trajlab.config._sections.perspective import VIEW_DETECTIONS, PerspectiveConfig  # noqa: F401
from trajlab.config._sections.projection import ProjectionConfig
from trajlab.config._sections.resampling import ResamplingConfig
from trajlab.config._sections.stitching import ImputationConfig, StitchingConfig
from trajlab.config._sections.surroundings import SurroundingsConfig

#: Section name -> section class, in pipeline order.
SECTIONS = {
    "projection": ProjectionConfig,
    "perspective": PerspectiveConfig,
    "alignment": AlignmentConfig,
    "stitching": StitchingConfig,
    "imputation": ImputationConfig,
    "kinematics": KinematicsConfig,
    "lanes": LanesConfig,
    "lane_change": LaneChangeConfig,
    "resampling": ResamplingConfig,
    "surroundings": SurroundingsConfig,
}

#: Top-level keys of a preset that are not pipeline sections: the site description, free notes and the options of a
#: dataset runner that acts before the pipeline (``dataset``, e.g. ``trajlab.datasets.i24.run_i24motion``).
NON_PIPELINE_KEYS = ("site", "notes", "dataset")

# Field names of every section, for introspection and tests.
SECTION_FIELDS = {name: [f.name for f in fields(cls)] for name, cls in SECTIONS.items()}

# =============================================================================
# Flat aliases: everything about the old flat names is in this block
# =============================================================================
#: Old flat names -> (section, field).
FLAT_ALIASES = {
    "enable_projection": ("projection", "enabled"),
    "direction_consistency_min": ("projection", "direction_consistency_min"),
    "enable_alignment": ("alignment", "enabled"),
    "align_km_step": ("alignment", "km_step"),
    "align_smoothing_sigma_m": ("alignment", "smoothing_sigma_m"),
    "align_quantile": ("alignment", "quantile"),
    "align_target_offset_m": ("alignment", "target_offset_m"),
    "align_edge_freeze_bins": ("alignment", "edge_freeze_bins"),
    "enable_stitching": ("stitching", "enabled"),
    "stitching_stages": ("stitching", "stages"),
    "enable_imputation": ("imputation", "enabled"),
    "imputation_fps": ("imputation", "fps"),
    "max_impute_gap_sec": ("imputation", "max_gap_sec"),
    "enable_kinematics": ("kinematics", "enabled"),
    "frame_rate": ("kinematics", "frame_rate"),
    "smooth_window_sec": ("kinematics", "smooth_window_sec"),
    "smooth_window_frames": ("kinematics", "smooth_window_frames"),
    "poly_order": ("kinematics", "poly_order"),
    "max_reversal_m": ("kinematics", "max_reversal_m"),
    "enable_lanes": ("lanes", "enabled"),
    "n_main_lanes": ("lanes", "n_main_lanes"),
    "max_lanes": ("lanes", "n_main_lanes"),
    "auxiliary_lane_zones": ("lanes", "auxiliary_lane_zones"),
    "gmm_lon_step": ("lanes", "lon_step_m"),
    "gmm_window_size": ("lanes", "window_size_m"),
    "gmm_max_drift": ("lanes", "max_drift_m"),
    "enable_lane_correction": ("lane_change", "enabled"),
    "lc_lat_speed_threshold_mps": ("lane_change", "lat_speed_threshold_mps"),
    "lc_median_kernel_sec": ("lane_change", "median_kernel_sec"),
    "lc_sewma_halfwidth_sec": ("lane_change", "sewma_halfwidth_sec"),
    "lc_sewma_alpha": ("lane_change", "sewma_alpha"),
    "lc_min_displacement_m": ("lane_change", "min_displacement_m"),
    "output_rate_hz": ("resampling", "rate_hz"),
    "enable_surroundings": ("surroundings", "enabled"),
    "default_vehicle_length_m": ("surroundings", "default_vehicle_length_m"),
}

#: Flat names used by other projects: silent aliases.
#: All other flat names emit a DeprecationWarning; ``max_lanes`` additionally
#: was renamed to ``n_main_lanes`` and keeps warning.
EXTERNALLY_USED_FLAT_NAMES = frozenset(
    {
        "enable_projection",
        "enable_alignment",
        "enable_stitching",
        "enable_imputation",
        "enable_kinematics",
        "enable_lanes",
        "enable_lane_correction",
        "enable_surroundings",
        "smooth_window_sec",
        "smooth_window_frames",
        "poly_order",
        "max_reversal_m",
        "gmm_lon_step",
        "gmm_window_size",
        "gmm_max_drift",
    }
)


def _flat_target(name: str) -> tuple[str, str]:
    """Return ``(section, field)`` of a flat alias and emit its ``DeprecationWarning`` (see ``FLAT_ALIASES``).

    The warning points at the caller of the ``PipelineConfig`` method that calls this function (``stacklevel=3``).
    ``EXTERNALLY_USED_FLAT_NAMES`` stay silent, except ``max_lanes``, which was renamed.

    Args:
        name: Flat name (a key of ``FLAT_ALIASES``).

    Returns:
        The aliased section name and field name.
    """
    section, attr = FLAT_ALIASES[name]
    if name == "max_lanes":
        warnings.warn(
            "PipelineConfig.max_lanes is deprecated; use config.lanes.n_main_lanes", DeprecationWarning, stacklevel=3
        )
    elif name not in EXTERNALLY_USED_FLAT_NAMES:
        warnings.warn(
            f"PipelineConfig.{name} is deprecated; use config.{section}.{attr}", DeprecationWarning, stacklevel=3
        )
    return section, attr


# =============================================================================
# The configuration
# =============================================================================
@dataclass(init=False)
class PipelineConfig:
    """Configuration of the trajectory processing pipeline.

    One section per step; all defaults are calibrated for 30 Hz drone or
    overhead-camera data on three-lane motorways. Old flat names are
    accepted as keywords and attributes (see the module docstring).

    Example::

        config = PipelineConfig(
            lanes=LanesConfig(n_main_lanes=3, auxiliary_lane_zones=[AuxLaneZone(420.0, 780.0)]),
            resampling=ResamplingConfig(rate_hz=10.0),
        )
        config.kinematics.poly_order = 2

    Attributes:
        projection: Step 1. Defaults to ``ProjectionConfig()``.
        perspective: Optional perspective correction of tall vehicles (after Step 1). Defaults to
            ``PerspectiveConfig()``.
        alignment: Step 2. Defaults to ``AlignmentConfig()``.
        stitching: Optional stitching. Defaults to ``StitchingConfig()``.
        imputation: Optional imputation. Defaults to ``ImputationConfig()``.
        kinematics: Step 3. Defaults to ``KinematicsConfig()``.
        lanes: Step 4. Defaults to ``LanesConfig()``.
        lane_change: Step 5. Defaults to ``LaneChangeConfig()``.
        resampling: Common output grid. Defaults to ``ResamplingConfig()``.
        surroundings: Step 6. Defaults to ``SurroundingsConfig()``.
        round_decimals: Decimals all float64 output columns are rounded to at the end; ``None`` keeps full precision.
            Defaults to 2.

    Args:
        projection: Section object, dict of its fields, or None for the defaults.
        perspective: Section object, dict of its fields, or None for the defaults.
        alignment: Section object, dict of its fields, or None for the defaults.
        stitching: Section object, dict of its fields, or None for the defaults.
        imputation: Section object, dict of its fields, or None for the defaults.
        kinematics: Section object, dict of its fields, or None for the defaults.
        lanes: Section object, dict of its fields, or None for the defaults.
        lane_change: Section object, dict of its fields, or None for the defaults.
        resampling: Section object, dict of its fields, or None for the defaults.
        surroundings: Section object, dict of its fields, or None for the defaults.
        round_decimals: Decimals of the float64 output columns; None keeps full precision.
        **flat: Old flat names (keys of ``FLAT_ALIASES``), applied after the sections; deprecated names warn.

    Raises:
        TypeError: If a section has the wrong type or a keyword is neither a section nor a flat alias.
    """

    projection: ProjectionConfig
    perspective: PerspectiveConfig
    alignment: AlignmentConfig
    stitching: StitchingConfig
    imputation: ImputationConfig
    kinematics: KinematicsConfig
    lanes: LanesConfig
    lane_change: LaneChangeConfig
    resampling: ResamplingConfig
    surroundings: SurroundingsConfig
    round_decimals: int | None = 2

    def __init__(
        self,
        projection: ProjectionConfig | dict[str, Any] | None = None,
        perspective: PerspectiveConfig | dict[str, Any] | None = None,
        alignment: AlignmentConfig | dict[str, Any] | None = None,
        stitching: StitchingConfig | dict[str, Any] | None = None,
        imputation: ImputationConfig | dict[str, Any] | None = None,
        kinematics: KinematicsConfig | dict[str, Any] | None = None,
        lanes: LanesConfig | dict[str, Any] | None = None,
        lane_change: LaneChangeConfig | dict[str, Any] | None = None,
        resampling: ResamplingConfig | dict[str, Any] | None = None,
        surroundings: SurroundingsConfig | dict[str, Any] | None = None,
        round_decimals: int | None = 2,
        **flat: Any,  # values of the flat aliases; their types are those of the aliased fields
    ) -> None:
        given = dict(projection=projection, perspective=perspective, alignment=alignment, stitching=stitching,
                     imputation=imputation, kinematics=kinematics, lanes=lanes, lane_change=lane_change,
                     resampling=resampling, surroundings=surroundings)  # fmt: skip
        for name, cls in SECTIONS.items():
            value = given[name]
            if value is None:
                value = cls()
            elif isinstance(value, dict):
                value = cls(**value)
            elif not isinstance(value, cls):
                raise TypeError(f"PipelineConfig.{name} must be a {cls.__name__}, got {type(value).__name__}")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "round_decimals", round_decimals)

        unknown = [k for k in flat if k not in FLAT_ALIASES]
        if unknown:
            raise TypeError(f"PipelineConfig() got unexpected keyword argument(s): {unknown}")
        for name, value in flat.items():
            section, attr = _flat_target(name)
            setattr(getattr(self, section), attr, value)
        if "auxiliary_lane_zones" in flat:  # zones given flat are converted and checked once all flat names are set
            self.lanes.__post_init__()

    def __getattr__(self, name: str) -> Any:
        """Read a flat alias from its section (only called when the normal lookup fails).

        Args:
            name: Attribute name.

        Returns:
            The value of the aliased section field (any type).

        Raises:
            AttributeError: If ``name`` is not a flat alias.
        """
        if name in FLAT_ALIASES:
            section, attr = _flat_target(name)
            return getattr(object.__getattribute__(self, section), attr)
        raise AttributeError(f"'PipelineConfig' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute; a flat alias writes the aliased section field (zones are re-validated).

        Args:
            name: Attribute name (a section, ``round_decimals`` or a flat alias).
            value: New value.
        """
        if name not in FLAT_ALIASES:
            object.__setattr__(self, name, value)
            return
        section, attr = _flat_target(name)
        setattr(getattr(self, section), attr, value)
        if name == "auxiliary_lane_zones":
            self.lanes.__post_init__()

    def get_smooth_window_frames(self, fs: float | None = None) -> int:
        """Return the Savitzky-Golay window in frames (pass-through kept for existing callers; see ``kinematics``).

        Args:
            fs: Sampling rate [Hz]. None: ``kinematics.frame_rate``.

        Returns:
            The window in frames, see ``KinematicsConfig.get_smooth_window_frames``.
        """
        return self.kinematics.get_smooth_window_frames(fs)

    # -- serialisation -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a nested dict of plain values (JSON-compatible).

        Returns:
            Dict ``{section: {field: value}}`` for every section of ``SECTIONS`` plus ``"round_decimals"``.
        """
        out: dict[str, Any] = {name: asdict(getattr(self, name)) for name in SECTIONS}
        out["round_decimals"] = self.round_decimals
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineConfig:
        """Build a configuration from ``to_dict`` output.

        Unknown top-level keys are ignored with a ``UserWarning``, except comments (keys starting with ``_``),
        ``site`` / ``notes`` and ``dataset`` (options of a dataset runner, e.g. ``trajlab.datasets.i24.run_i24motion``,
        that act before the pipeline).

        Args:
            data: Nested dict as returned by ``to_dict``. Missing sections or fields take their defaults.

        Returns:
            A new ``PipelineConfig``.
        """
        unknown = [k for k in data if k not in SECTIONS and k != "round_decimals" and not k.startswith("_")
                   and k not in NON_PIPELINE_KEYS]  # fmt: skip
        if unknown:
            msg = f"PipelineConfig.from_dict ignores unknown top-level keys: {unknown}"
            warnings.warn(msg, UserWarning, stacklevel=2)
        sections = {name: SECTIONS[name](**data[name]) for name in SECTIONS if name in data}
        return cls(**sections, round_decimals=data.get("round_decimals", 2))

    def to_json(self, path: Path | str | None = None, indent: int = 2) -> str:
        """Serialise the configuration to JSON, optionally writing it to ``path``.

        Args:
            path: File to write (UTF-8, with a final newline). ``None`` only returns the string.
            indent: JSON indentation.

        Returns:
            The JSON text (without the final newline).
        """
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: Path | str) -> PipelineConfig:
        """Read a configuration from a JSON file path or a JSON string.

        Args:
            source: Path to a JSON file, or the JSON text itself (recognized by its leading ``{``).

        Returns:
            A new ``PipelineConfig``.
        """
        text = str(source)
        if not text.lstrip().startswith("{"):
            text = Path(source).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))


__all__ = ["AuxLaneZone", "PipelineConfig", *[cls.__name__ for cls in SECTIONS.values()], "FLAT_ALIASES"]
