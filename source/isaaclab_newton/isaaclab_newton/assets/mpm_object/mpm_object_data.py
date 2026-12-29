# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warp as wp

from isaaclab.utils.warp import ProxyArray

from isaaclab_newton.physics import NewtonManager
from isaaclab_newton.sim.spawners.mpm.mpm_cfg import MPMParticleMaterialCfg

from ..deformable_object.deformable_object_data import DeformableObjectData
from ..deformable_object.kernels import gather_particles
from .kernels import gather_density

MATERIAL_PARAMETERS: tuple[str, ...] = tuple(MPMParticleMaterialCfg.__dataclass_fields__)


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
        self._particle_material: dict[str, ProxyArray] = {}

    particle_pos_w = DeformableObjectData.nodal_pos_w
    particle_vel_w = DeformableObjectData.nodal_vel_w
    particle_state_w = DeformableObjectData.nodal_state_w

    def particle_material(self, name: str) -> ProxyArray:
        """Return a material parameter of the particles, read from the Newton model.

        Args:
            name: A field of :class:`~isaaclab_newton.sim.spawners.mpm.MPMParticleMaterialCfg`. ``"density"``
                [kg/m^3] is the particle mass over the cube of twice its radius, zero for kinematic particles.
                This solver density can differ from the configured grid density when particle volume
                differs from grid cell volume or an explicit particle mass is supplied.

        Returns:
            The values, shape (num_instances, particles_per_object). The array is reused by later calls with the
            same name.

        Raises:
            ValueError: The name is not a material parameter.
        """
        if name not in MATERIAL_PARAMETERS:
            raise ValueError(f"Unknown MPM material parameter {name!r}; expected one of {MATERIAL_PARAMETERS}.")
        if name not in self._particle_material:
            shape = (self._num_instances, self._particles_per_body)
            self._particle_material[name] = ProxyArray(wp.empty(shape, dtype=wp.float32, device=self.device))
        values = self._particle_material[name]
        model = self._backend_manager.backend.model
        if name == "density":
            kernel, inputs = gather_density, [model.particle_mass, model.particle_radius]
        else:
            kernel, inputs = gather_particles, [getattr(model.mpm, name)]
        wp.launch(
            kernel,
            dim=(self._num_instances, self._particles_per_body),
            inputs=[*inputs, self._particle_offsets],
            outputs=[values.warp],
            device=self.device,
        )
        return values
