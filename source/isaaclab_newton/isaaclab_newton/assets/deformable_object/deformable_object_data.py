# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warp as wp

from isaaclab.assets.deformable_object.base_deformable_object_data import BaseDeformableObjectData
from isaaclab.utils.buffers import TimestampedBuffer, reset_timestamps
from isaaclab.utils.warp import ProxyArray

from isaaclab_newton.physics import NewtonManager

from .kernels import _TILE_THRESHOLD, gather_particle_state, gather_particles, particle_mean, particle_root_means, vec6f


class DeformableObjectData(BaseDeformableObjectData):
    """Data container for a deformable object (Newton backend).

    Newton stores all particles in flat arrays (``model.particle_q``, ``state.particle_qd``).
    This data class builds a per-instance view by gathering from the flat arrays using
    precomputed offsets.

    The data is lazily updated, meaning that the data is only updated when it is accessed.
    """

    def __init__(
        self,
        particle_offsets: wp.array,
        particles_per_body: int,
        num_instances: int,
        device: str,
        *,
        backend_manager: NewtonManager | None = None,
    ):
        """Initialize the Newton deformable object data.

        Args:
            particle_offsets: Per-instance start offset into the flat particle array.
                Shape is (num_instances,) with dtype int32.
            particles_per_body: Number of particles per deformable body instance.
            num_instances: Number of deformable body instances.
            device: The device used for processing.
            backend_manager: Newton physics manager that owns the simulation state.
                Defaults to the active simulation's manager (deprecated; pass it explicitly).
        """
        if backend_manager is None:
            backend_manager = NewtonManager._deprecated_active("DeformableObjectData()")
        self._backend_manager = backend_manager
        super().__init__(device)

        # Store dimensions and indexing
        self._backend_timestamp = -1
        self._particle_offsets = particle_offsets
        self._particles_per_body = particles_per_body
        self._num_instances = num_instances

        # Initialize lazy buffers
        nodal_shape = (num_instances, particles_per_body)
        self._nodal_pos_w = TimestampedBuffer(wp.zeros(nodal_shape, dtype=wp.vec3f, device=device))
        self._nodal_vel_w = TimestampedBuffer(wp.zeros(nodal_shape, dtype=wp.vec3f, device=device))
        self._nodal_state_w = TimestampedBuffer(wp.empty(nodal_shape, dtype=vec6f, device=device))
        self._root_pos_w = TimestampedBuffer(wp.empty(num_instances, dtype=wp.vec3f, device=device))
        self._root_vel_w = TimestampedBuffer(wp.empty(num_instances, dtype=wp.vec3f, device=device))
        self._nodal_pos_w_ta = ProxyArray(self._nodal_pos_w.data)
        self._nodal_vel_w_ta = ProxyArray(self._nodal_vel_w.data)
        self._nodal_state_w_ta = ProxyArray(self._nodal_state_w.data)
        self._root_pos_w_ta = ProxyArray(self._root_pos_w.data)
        self._root_vel_w_ta = ProxyArray(self._root_vel_w.data)

    ##
    # Defaults.
    ##

    default_nodal_state_w: ProxyArray = None
    """Default nodal state ``[nodal_pos, nodal_vel]`` in simulation world frame.
    Shape is (num_instances, particles_per_body) with dtype vec6f.
    """

    ##
    # Kinematic commands.
    ##

    nodal_kinematic_target: ProxyArray = None
    """Simulation mesh kinematic targets for the deformable bodies.
    Shape is (num_instances, particles_per_body) with dtype vec4f.
    """

    def _needs_refresh(self, buffer: TimestampedBuffer) -> bool:
        # A warm host cache must never suppress the gather that future graph launches need.
        if self._particle_offsets.device.is_capturing:
            return True
        # Replay advances Newton's state without calling the asset's update(dt) on the host.
        timestamp = self._backend_manager.backend.timestamp
        if timestamp != self._backend_timestamp:
            self.invalidate_cached_state()
            self._backend_timestamp = timestamp
        return buffer.timestamp < self._sim_timestamp

    @property
    def nodal_pos_w(self) -> ProxyArray:
        """Nodal positions in simulation world frame [m]. Shape is (num_instances, particles_per_body) vec3f."""
        if self._needs_refresh(self._nodal_pos_w):
            state = self._backend_manager.backend.state_0
            wp.launch(
                gather_particles,
                dim=(self._num_instances, self._particles_per_body),
                inputs=[state.particle_q, self._particle_offsets],
                outputs=[self._nodal_pos_w.data],
                device=self.device,
            )
            self._nodal_pos_w.timestamp = self._sim_timestamp
        return self._nodal_pos_w_ta

    @property
    def nodal_vel_w(self) -> ProxyArray:
        """Nodal velocities in simulation world frame [m/s]. Shape is (num_instances, particles_per_body) vec3f."""
        if self._needs_refresh(self._nodal_vel_w):
            state = self._backend_manager.backend.state_0
            wp.launch(
                gather_particles,
                dim=(self._num_instances, self._particles_per_body),
                inputs=[state.particle_qd, self._particle_offsets],
                outputs=[self._nodal_vel_w.data],
                device=self.device,
            )
            self._nodal_vel_w.timestamp = self._sim_timestamp
        return self._nodal_vel_w_ta

    @property
    def nodal_state_w(self) -> ProxyArray:
        """Nodal state ``[nodal_pos, nodal_vel]`` in simulation world frame [m, m/s].

        Shape is (num_instances, particles_per_body) vec6f.
        """
        if self._needs_refresh(self._nodal_state_w):
            state = self._backend_manager.backend.state_0
            wp.launch(
                gather_particle_state,
                dim=(self._num_instances, self._particles_per_body),
                inputs=[state.particle_q, state.particle_qd, self._particle_offsets],
                outputs=[self._nodal_state_w.data],
                device=self.device,
            )
            self._nodal_state_w.timestamp = self._sim_timestamp
        return self._nodal_state_w_ta

    ##
    # Derived properties.
    ##

    def get_root_pos_vel_w(self) -> tuple[ProxyArray, ProxyArray]:
        """Return both particle means, sharing one CUDA launch when both need refreshing."""
        if (
            self._needs_refresh(self._root_pos_w)
            and self._needs_refresh(self._root_vel_w)
            and self._particles_per_body >= _TILE_THRESHOLD
            and self._particle_offsets.device.is_cuda
        ):
            state = self._backend_manager.backend.state_0
            wp.launch_tiled(
                particle_root_means,
                dim=(2, self._num_instances),
                inputs=[state.particle_q, state.particle_qd, self._particle_offsets, self._particles_per_body],
                outputs=[self._root_pos_w.data, self._root_vel_w.data],
                block_dim=256,
                device=self.device,
            )
            self._root_pos_w.timestamp = self._root_vel_w.timestamp = self._sim_timestamp
            return self._root_pos_w_ta, self._root_vel_w_ta
        return self.root_pos_w, self.root_vel_w

    @property
    def root_pos_w(self) -> ProxyArray:
        """Root position from nodal positions [m]. Shape is (num_instances,) vec3f.

        This quantity is computed as the mean of the nodal positions.
        """
        if self._needs_refresh(self._root_pos_w):
            particle_mean(
                self._backend_manager.backend.state_0.particle_q,
                self._particle_offsets,
                self._particles_per_body,
                self._root_pos_w.data,
            )
            self._root_pos_w.timestamp = self._sim_timestamp
        return self._root_pos_w_ta

    @property
    def root_vel_w(self) -> ProxyArray:
        """Root velocity from nodal velocities [m/s]. Shape is (num_instances,) vec3f.

        This quantity is computed as the mean of the nodal velocities.
        """
        if self._needs_refresh(self._root_vel_w):
            particle_mean(
                self._backend_manager.backend.state_0.particle_qd,
                self._particle_offsets,
                self._particles_per_body,
                self._root_vel_w.data,
            )
            self._root_vel_w.timestamp = self._sim_timestamp
        return self._root_vel_w_ta

    def _reset_pose(self) -> None:
        """Invalidate particle positions and derived state."""
        reset_timestamps((self._nodal_pos_w, self._root_pos_w, self._nodal_state_w))

    def _reset_velocity(self) -> None:
        """Invalidate particle velocities and derived state."""
        reset_timestamps((self._nodal_vel_w, self._root_vel_w, self._nodal_state_w))

    def invalidate_cached_state(self) -> None:
        self._reset_pose()
        self._reset_velocity()
