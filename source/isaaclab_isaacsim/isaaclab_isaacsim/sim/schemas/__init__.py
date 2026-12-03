# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility exports for PhysX schemas now owned by :mod:`isaaclab_ov`."""

# Preserve tendon-hook registration for callers that only import this package.
from isaaclab_ov.sim import schemas as _schemas  # noqa: F401

from isaaclab.utils.module import lazy_export

lazy_export()
