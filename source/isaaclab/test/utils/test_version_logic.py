# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for version comparison utilities that need no simulator."""

import pytest

from isaaclab.utils.version import compare_versions

pytestmark = pytest.mark.pr


@pytest.mark.parametrize(
    "v1,v2,expected",
    [
        # Equal versions, including implicit trailing zeros
        ("1.0.0", "1.0.0", 0),
        ("1", "1.0.0.0", 0),
        ("0", "0.0.0", 0),
        # Major, minor, and patch differences in both directions (numeric, not lexical)
        ("2.0.0", "1.99.99", 1),
        ("1.0.0", "2.0.0", -1),
        ("1.10.0", "1.9.99", 1),
        ("1.4.0", "1.5.0", -1),
        ("2.5.10", "2.5.9", 1),
        ("1.0.4", "1.0.5", -1),
        # Extended versions
        ("1.2.3.4.5", "1.2.3.4", 1),
        # Large numbers
        ("999.999.999", "1000.0.0", -1),
    ],
)
def test_version_comparisons(v1, v2, expected):
    """Test version comparisons with various scenarios."""
    assert compare_versions(v1, v2) == expected
