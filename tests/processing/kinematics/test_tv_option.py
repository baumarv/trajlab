# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""TV reconstruction as a pipeline option: mandatory admissible speed bands and edge
exclusion, flag columns."""

import numpy as np
import pandas as pd
import pytest

from trajlab import conventions as C
from trajlab.config import KinematicsConfig
from trajlab.processing.kinematics.filters import compute_reconstruction_flags, validate_reconstruction_spec

SPEC = {"method": "tv", "params": {"lam": 0.1, "order": 3}, "admissible_v_bands": [[10.0, 30.0]], "edge_s": 5.0}


@pytest.mark.parametrize("drop", ["admissible_v_bands", "edge_s", "method"])
def test_spec_without_mandatory_key_is_rejected(drop):
    with pytest.raises(ValueError, match="mandatory|needs"):
        KinematicsConfig(reconstruction={k: v for k, v in SPEC.items() if k != drop})


def test_invalid_edge_or_band_is_rejected():
    with pytest.raises(ValueError):
        validate_reconstruction_spec({**SPEC, "edge_s": -1})
    with pytest.raises(ValueError):
        validate_reconstruction_spec({**SPEC, "admissible_v_bands": [[30.0, 10.0]]})
    KinematicsConfig(reconstruction=SPEC)  # complete spec passes
    assert KinematicsConfig().reconstruction is None  # off by default


def test_flags_mark_admissible_vehicles_and_track_edges():
    t = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.arange(0, 20, 0.1), unit="s")
    frame = pd.concat([pd.DataFrame({C.ID: 1, C.TIME: t, C.SPEED: 20 * C.KMH_PER_MPS}),
                       pd.DataFrame({C.ID: 2, C.TIME: t, C.SPEED: 35 * C.KMH_PER_MPS})], ignore_index=True)  # fmt: skip
    out = compute_reconstruction_flags(frame, SPEC)
    assert out.loc[out[C.ID] == 1, C.RECON_ADMISSIBLE].all() and not out.loc[out[C.ID] == 2, C.RECON_ADMISSIBLE].any()
    edge = out.loc[out[C.ID] == 1, C.RECON_EDGE].to_numpy()
    assert edge[:50].all() and edge[-50:].all() and not edge[50:-50].any()  # 5 s at 10 Hz at both ends
