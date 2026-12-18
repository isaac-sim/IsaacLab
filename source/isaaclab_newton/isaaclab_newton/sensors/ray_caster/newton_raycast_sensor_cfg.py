# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Newton BVH ray-cast sensor."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.sensors.ray_caster.ray_caster_cfg import RayCasterCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .newton_raycast_sensor import NewtonRaycastSensor


@configclass
class NewtonRaycastSensorCfg(RayCasterCfg):
    """Configuration for the Newton BVH ray-cast sensor.

    Rays are cast through the model's shape BVH against the collision shapes at or
    below :attr:`mesh_prim_paths`, including those of dynamic bodies.
    """

    class_type: type[NewtonRaycastSensor] | str = "{DIR}.newton_raycast_sensor:NewtonRaycastSensor"

    mesh_prim_paths: list[str] = []
    """Prim path expressions of the geometry the rays hit; empty hits every collision shape.

    Each expression is matched against whole prim paths like
    :func:`~isaaclab.sim.utils.find_matching_prims`, and selects the collision shapes at or below
    the prims it matches, static or dynamic.
    """
