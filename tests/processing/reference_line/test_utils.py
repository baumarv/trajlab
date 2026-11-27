# SPDX-FileCopyrightText: 2026 Marvin V. Baumann
# SPDX-License-Identifier: MIT
"""Tests of the geometry utilities."""


def test_extract_ref_lines(example_ref_lines):
    """Both directions of the synthetic example yield a reference line."""
    ref_line_east, ref_line_west = example_ref_lines
    assert ref_line_east is not None
    assert ref_line_west is not None
