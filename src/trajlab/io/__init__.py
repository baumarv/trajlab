# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Input and output: readers of the public trajectory datasets, synthetic scenarios, OpenDRIVE.

* ``readers``: one reader per public trajectory dataset onto the internal format (``read_dataset`` dispatches by
  name).
* ``synthetic``: straight-road scenarios with known ground truth.
* ``opendrive``: minimal OpenDRIVE reader (reference lines and lane boundaries).

Conventions: road-related coordinates ``pos_lon`` [m] along the direction of travel and ``pos_lat`` [m] to the left
of it; lane 0 = auxiliary or ramp lane, 1 = rightmost main lane, -1 = not assigned.
"""

__all__: list[str] = []
