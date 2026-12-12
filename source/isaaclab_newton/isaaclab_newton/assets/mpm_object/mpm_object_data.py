# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warp as wp

from isaaclab.assets.deformable_object.base_deformable_object_data import BaseDeformableObjectData
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.utils.warp import ProxyArray

from isaaclab_newton.physics import NewtonManager
from isaaclab_newton.sim.spawners.mpm.mpm_cfg import MPMParticleMaterialCfg

from .kernels import (
    compute_mean_vec3f_over_particles,
    compute_particle_state_w,
    gather_particles_density,
    gather_particles_float,
    gather_particles_vec3f,
    vec6f,
)

MATERIAL_PARAMETERS: tuple[str, ...] = tuple(MPMParticleMaterialCfg.__dataclass_fields__)
"""Names of the material parameters of MPM particles, the fields of :class:`MPMParticleMaterialCfg`."""


class MPMObjectData(BaseDeformableObjectData):
    """Data container for a Newton MPM particle object."""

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
        self._backend_manager = backend_manager
        super().__init__(device)
        self._particle_offsets = particle_offsets
        self._particles_per_object = particles_per_object
        self._num_instances = num_instances

        particle_shape = (num_instances, particles_per_object)
        self._particle_pos_w = TimestampedBuffer(wp.empty(particle_shape, dtype=wp.vec3f, device=device))
        self._particle_vel_w = TimestampedBuffer(wp.empty(particle_shape, dtype=wp.vec3f, device=device))
        self._particle_state_w = TimestampedBuffer(wp.empty(particle_shape, dtype=vec6f, device=device))
        self._root_pos_w = TimestampedBuffer(wp.empty(num_instances, dtype=wp.vec3f, device=device))
        self._root_vel_w = TimestampedBuffer(wp.empty(num_instances, dtype=wp.vec3f, device=device))
        self._particle_pos_w_ta = ProxyArray(self._particle_pos_w.data)
        self._particle_vel_w_ta = ProxyArray(self._particle_vel_w.data)
        self._particle_state_w_ta = ProxyArray(self._particle_state_w.data)
        self._root_pos_w_ta = ProxyArray(self._root_pos_w.data)
        self._root_vel_w_ta = ProxyArray(self._root_vel_w.data)

        self._particle_material: dict[str, ProxyArray] = {}

        self.default_nodal_state_w: ProxyArray | None = None
        self.default_particle_state_w: ProxyArray | None = None
        self.nodal_kinematic_target: ProxyArray | None = None

    @property
    def particle_pos_w(self) -> ProxyArray:
        """Particle positions in simulation world frame [m]."""
        if self._particle_pos_w.timestamp < self._sim_timestamp:
            state = self._backend_manager.backend.state_0
            wp.launch(
                gather_particles_vec3f,
                dim=(self._num_instances, self._particles_per_object),
                inputs=[state.particle_q, self._particle_offsets],
                outputs=[self._particle_pos_w.data],
                device=self.device,
            )
            self._particle_pos_w.timestamp = self._sim_timestamp
        return self._particle_pos_w_ta

    def particle_material(self, name: str) -> ProxyArray:
        """Return a material parameter of the particles, read from the Newton model.

        Args:
            name: A field of :class:`~isaaclab_newton.sim.spawners.mpm.MPMParticleMaterialCfg`. ``"density"``
                [kg/m^3] is the particle mass over the cube of twice its radius, zero for kinematic particles.

        Returns:
            The values, shape (num_instances, particles_per_object). The array is reused by later calls with the
            same name.

        Raises:
            ValueError: The name is not a material parameter.
        """
        if name not in MATERIAL_PARAMETERS:
            raise ValueError(f"Unknown MPM material parameter {name!r}; expected one of {MATERIAL_PARAMETERS}.")
        if name not in self._particle_material:
            shape = (self._num_instances, self._particles_per_object)
            self._particle_material[name] = ProxyArray(wp.empty(shape, dtype=wp.float32, device=self.device))
        values = self._particle_material[name]
        model = self._backend_manager.backend.model
        if name == "density":
            kernel, inputs = gather_particles_density, [model.particle_mass, model.particle_radius]
        else:
            kernel, inputs = gather_particles_float, [getattr(model.mpm, name)]
        wp.launch(
            kernel,
            dim=(self._num_instances, self._particles_per_object),
            inputs=[*inputs, self._particle_offsets],
            outputs=[values.warp],
            device=self.device,
        )
        return values

    @property
    def particle_vel_w(self) -> ProxyArray:
        """Particle velocities in simulation world frame [m/s]."""
        if self._particle_vel_w.timestamp < self._sim_timestamp:
            state = self._backend_manager.backend.state_0
            wp.launch(
                gather_particles_vec3f,
                dim=(self._num_instances, self._particles_per_object),
                inputs=[state.particle_qd, self._particle_offsets],
                outputs=[self._particle_vel_w.data],
                device=self.device,
            )
            self._particle_vel_w.timestamp = self._sim_timestamp
        return self._particle_vel_w_ta

    @property
    def particle_state_w(self) -> ProxyArray:
        """Particle state ``[pos, vel]`` in simulation world frame [m, m/s]."""
        if self._particle_state_w.timestamp < self._sim_timestamp:
            wp.launch(
                compute_particle_state_w,
                dim=(self._num_instances, self._particles_per_object),
                inputs=[self.particle_pos_w.warp, self.particle_vel_w.warp],
                outputs=[self._particle_state_w.data],
                device=self.device,
            )
            self._particle_state_w.timestamp = self._sim_timestamp
        return self._particle_state_w_ta

    @property
    def nodal_pos_w(self) -> ProxyArray:
        return self.particle_pos_w

    @property
    def nodal_vel_w(self) -> ProxyArray:
        return self.particle_vel_w

    @property
    def nodal_state_w(self) -> ProxyArray:
        return self.particle_state_w

    @property
    def root_pos_w(self) -> ProxyArray:
        """Mean particle position per instance in simulation world frame [m]."""
        if self._root_pos_w.timestamp < self._sim_timestamp:
            wp.launch(
                compute_mean_vec3f_over_particles,
                dim=(self._num_instances,),
                inputs=[self.particle_pos_w.warp, self._particles_per_object],
                outputs=[self._root_pos_w.data],
                device=self.device,
            )
            self._root_pos_w.timestamp = self._sim_timestamp
        return self._root_pos_w_ta

    @property
    def root_vel_w(self) -> ProxyArray:
        """Mean particle velocity per instance in simulation world frame [m/s]."""
        if self._root_vel_w.timestamp < self._sim_timestamp:
            wp.launch(
                compute_mean_vec3f_over_particles,
                dim=(self._num_instances,),
                inputs=[self.particle_vel_w.warp, self._particles_per_object],
                outputs=[self._root_vel_w.data],
                device=self.device,
            )
            self._root_vel_w.timestamp = self._sim_timestamp
        return self._root_vel_w_ta
