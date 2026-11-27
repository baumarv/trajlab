# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Environment variables: the TRAJLAB_* names, defaults and required variables."""

import pytest

from trajlab import env as tl_env


def test_names():
    assert tl_env.name("DATA_ROOT") == tl_env.name("TRAJLAB_DATA_ROOT") == "TRAJLAB_DATA_ROOT"


def test_only_the_trajlab_name_is_read():
    environ = {"TP_DATA_ROOT": "old"}  # the names before the rename are not read
    assert tl_env.get("TRAJLAB_DATA_ROOT", environ=environ) is None
    assert tl_env.get("TRAJLAB_DATA_ROOT", environ={"TRAJLAB_DATA_ROOT": "new"}) == "new"


def test_default_and_require():
    assert tl_env.get("TRAJLAB_NOT_SET_ANYWHERE", "d", environ={}) == "d"
    with pytest.raises(KeyError, match="TRAJLAB_NOT_SET_ANYWHERE"):
        tl_env.require("TRAJLAB_NOT_SET_ANYWHERE", environ={})
