# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for version comparison utilities."""

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation()

import pytest
from packaging.version import Version

from isaaclab.utils.version import get_isaac_sim_version

pytestmark = pytest.mark.integration


def test_get_isaac_sim_version():
    """Test that get_isaac_sim_version returns cached Version object."""
    # Call twice to ensure caching works
    version1 = get_isaac_sim_version()
    version2 = get_isaac_sim_version()

    # Should return the same object (cached)
    assert version1 is version2

    # Should return a packaging.version.Version object
    assert isinstance(version1, Version)

    # Major version should be reasonable
    assert version1.major >= 4

    # Minor and micro should be non-negative
    assert version1.minor >= 0
    assert version1.micro >= 0
