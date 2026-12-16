# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warp as wp

from isaaclab.utils.warp import ProxyArray

from isaaclab_newton.physics import NewtonManager

from ..deformable_object.deformable_object_data import DeformableObjectData


class MPMObjectData(DeformableObjectData):
    """MPM particles share the nodal state and reductions of Newton deformable bodies."""

    __backend_name__: str = "newton"

    def __init__(
        self,
        particle_offsets: wp.array,
        particles_per_object: int,
        num_instances: int,
        device: str,
        *,
        backend_manager: NewtonManager | None = None,
    ):
        if backend_manager is None:
            backend_manager = NewtonManager._deprecated_active("MPMObjectData()")
        super().__init__(particle_offsets, particles_per_object, num_instances, device, backend_manager=backend_manager)
        self.default_particle_state_w: ProxyArray | None = None

    particle_pos_w = DeformableObjectData.nodal_pos_w
    particle_vel_w = DeformableObjectData.nodal_vel_w
    particle_state_w = DeformableObjectData.nodal_state_w
