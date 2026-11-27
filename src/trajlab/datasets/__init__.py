# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Dataset-specific preparation before the pipeline, for datasets that need more than a reader.

* ``trajlab.datasets.i24``: I-24 MOTION (corridor windows, lateral correction per camera, filters and masks, the
  ramp frame, interchange excerpts and the runner of the main carriageway).

The readers themselves are in ``trajlab.io.readers``; the processing steps of ``trajlab.processing`` are the same for
every dataset.
"""

__all__: list[str] = []
