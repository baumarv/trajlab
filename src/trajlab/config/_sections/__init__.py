# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""The sections of ``PipelineConfig``: one module per pipeline step, each with its dataclass and allowed values.

Private: the names are public under ``trajlab.config`` and ``trajlab.config.pipeline``, which re-export them.

Conventions of the settings: road-related coordinates, ``pos_lon`` [m] along the direction of travel and
``pos_lat`` [m] to the left of it; lane 0 = auxiliary or ramp lane, 1 = rightmost main lane, -1 = not assigned.
The ``Attributes`` sections of the section classes are the source of the generated configuration reference
(``trajlab.config.schema``), so every field is documented there with unit and default, in field order.
"""

__all__: list[str] = []
