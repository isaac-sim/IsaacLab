# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVPhysX ray-caster sensors -- mixin + concrete RayCaster class."""

from __future__ import annotations

from isaaclab.sensors.ray_caster.base_ray_caster import BaseRayCaster


class RayCaster(BaseRayCaster):
    """OVPhysX RayCaster implementation."""
