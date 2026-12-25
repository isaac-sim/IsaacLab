# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from newton import ModelFlags

from isaaclab.assets.deformable_object.base_deformable_object import BaseDeformableObject
from isaaclab.utils.warp import ProxyArray
from isaaclab.utils.warp.memory import resolve_1d_indices, resolve_1d_mask, resolve_ids

from isaaclab_newton.sim.spawners.mpm.mpm import _SIMULATION_POINTS_SUFFIX

from ..deformable_object.kernels import (
    gather_particle_state,
    scatter_particle_state,
    scatter_particles,
    vec6f,
)
from .kernels import scatter_density
from .mpm_object_data import MATERIAL_PARAMETERS, MPMObjectData

if TYPE_CHECKING:
    from .mpm_object_cfg import MPMObjectCfg

logger = logging.getLogger(__name__)


class MPMObject(BaseDeformableObject):
    """Newton MPM particle object asset.

    The object is presented through Isaac Lab's deformable-object interface so it
    can participate in existing scene reset/update/state workflows while exposing
    particle-specific aliases on :attr:`data`.
    """

    cfg: MPMObjectCfg
    __backend_name__: str = "newton"

    _DTYPE_TO_TORCH_TRAILING_DIMS = {
        **BaseDeformableObject._DTYPE_TO_TORCH_TRAILING_DIMS,
        vec6f: (6,),
    }

    @property
    def data(self) -> MPMObjectData:
        return self._data

    @property
    def num_instances(self) -> int:
        return self._num_instances

    @property
    def num_bodies(self) -> int:
        return 1

    @property
    def max_sim_vertices_per_body(self) -> int:
        return self._particles_per_object

    @property
    def particles_per_object(self) -> int:
        """Number of particles generated for each environment instance."""
        return self._particles_per_object

    @property
    def particle_mask(self) -> wp.array:
        """Which particles of the Newton model belong to this object. Shape is (particle_count,), dtype bool."""
        if self._particle_mask is None:
            # Only allocate a model-wide mask when a consumer needs it.
            self._particle_mask = wp.zeros(
                self._backend_manager.backend.model.particle_count, dtype=wp.bool, device=self.device
            )
            wp.launch(
                scatter_particles,
                dim=(self.num_instances, self._particles_per_object),
                inputs=[self._ALL_ENV_MASK.reshape((-1, 1)), self._ALL_INDICES, self._particle_offsets, True],
                outputs=[self._particle_mask],
                device=self.device,
            )
        return self._particle_mask

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Reset selected particle instances to their default particle state."""
        if env_mask is not None:
            self.write_nodal_state_to_sim_mask(self.data.default_nodal_state_w.warp, env_mask=env_mask)
        else:
            self.write_nodal_state_to_sim_index(self.data.default_nodal_state_w.warp, env_ids=env_ids, full_data=True)

    def write_data_to_sim(self):
        """No-op; MPM particle writes are applied immediately by write methods."""

    def update(self, dt: float):
        self._data.update(dt)

    def write_nodal_state_to_sim_index(
        self,
        nodal_state: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        ids = self._resolve_env_ids(env_ids)
        self._scatter_to_sim(
            nodal_state, ids, full_data, vec6f, scatter_particle_state, ("particle_q", "particle_qd"), "nodal_state"
        )
        self._invalidate_caches(pos=True, vel=True)

    def write_nodal_pos_to_sim_index(
        self,
        nodal_pos: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        ids = self._resolve_env_ids(env_ids)
        self._scatter_to_sim(nodal_pos, ids, full_data, wp.vec3f, scatter_particles, ("particle_q",), "nodal_pos")
        self._invalidate_caches(pos=True)

    def write_nodal_velocity_to_sim_index(
        self,
        nodal_vel: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        ids = self._resolve_env_ids(env_ids)
        self._scatter_to_sim(nodal_vel, ids, full_data, wp.vec3f, scatter_particles, ("particle_qd",), "nodal_vel")
        self._invalidate_caches(vel=True)

    def write_nodal_kinematic_target_to_sim_index(
        self,
        targets: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        raise NotImplementedError("MPMObject does not support deformable kinematic targets.")

    def write_nodal_state_to_sim_mask(
        self,
        nodal_state: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        mask = self._resolve_mask(env_mask)
        self._scatter_to_sim(
            nodal_state, mask, True, vec6f, scatter_particle_state, ("particle_q", "particle_qd"), "nodal_state"
        )
        self._invalidate_caches(pos=True, vel=True)

    def write_nodal_pos_to_sim_mask(
        self,
        nodal_pos: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        mask = self._resolve_mask(env_mask)
        self._scatter_to_sim(nodal_pos, mask, True, wp.vec3f, scatter_particles, ("particle_q",), "nodal_pos")
        self._invalidate_caches(pos=True)

    def write_nodal_velocity_to_sim_mask(
        self,
        nodal_vel: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        mask = self._resolve_mask(env_mask)
        self._scatter_to_sim(nodal_vel, mask, True, wp.vec3f, scatter_particles, ("particle_qd",), "nodal_vel")
        self._invalidate_caches(vel=True)

    def write_nodal_kinematic_target_to_sim_mask(
        self,
        targets: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError("MPMObject does not support deformable kinematic targets.")

    def set_material_index(
        self,
        *,
        material: dict[str, torch.Tensor | wp.array | ProxyArray],
        env_ids: Sequence[int] | slice | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Set particle material properties using compact rows in environment index order.

        Args:
            material: Fields of :class:`~isaaclab_newton.sim.spawners.mpm.MPMParticleMaterialCfg` with shape
                (num_selected, particles_per_object) or (num_selected, 1) to broadcast within each environment.
                Density [kg/m³] updates mass and inverse mass at fixed radius. Kinematic particles and
                nonpositive or nonfinite density entries keep their masses.
            env_ids: Environment indices. Defaults to all environments.

        Raises:
            ValueError: A field name is unknown or its array is on the wrong device. No fields are written.
        """
        self._set_material(material, self._resolve_env_ids(env_ids))

    def set_material_mask(
        self,
        *,
        material: dict[str, torch.Tensor | wp.array | ProxyArray],
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        """Set particle material properties using full rows and a graph-capturable environment mask.

        Args:
            material: As in :meth:`set_material_index`, with one row for every environment.
            env_mask: Boolean mask selecting the environments to update. Defaults to all environments.
        """
        self._set_material(material, self._resolve_mask(env_mask))

    write_particle_state_to_sim_index = write_nodal_state_to_sim_index
    write_particle_pos_to_sim_index = write_nodal_pos_to_sim_index
    write_particle_velocity_to_sim_index = write_nodal_velocity_to_sim_index
    write_particle_state_to_sim_mask = write_nodal_state_to_sim_mask
    write_particle_pos_to_sim_mask = write_nodal_pos_to_sim_mask
    write_particle_velocity_to_sim_mask = write_nodal_velocity_to_sim_mask

    def _scatter_to_sim(self, data, selection, full_data: bool, dtype, kernel, targets, name: str) -> None:
        """Scatter per-environment particle data into the Newton state arrays in ``targets``."""
        num_rows = self.num_instances if full_data else selection.shape[0]
        data = self._as_warp(data, dtype, (num_rows, self._particles_per_object), name)
        for state in self._iter_particle_states():
            wp.launch(
                kernel,
                dim=(selection.shape[0], self._particles_per_object),
                inputs=[data, selection, self._particle_offsets, full_data],
                outputs=[getattr(state, target) for target in targets],
                device=self.device,
            )

    def _set_material(self, material: dict[str, torch.Tensor | wp.array | ProxyArray], selection: wp.array) -> None:
        # Validate the whole request before writing any field.
        rows = selection.shape[0]
        arrays = {}
        for name, values in material.items():
            if name not in MATERIAL_PARAMETERS:
                raise ValueError(f"Unknown MPM material parameter {name!r}; expected one of {MATERIAL_PARAMETERS}.")
            columns = 1 if values.shape[-1] == 1 else self._particles_per_object
            arrays[name] = self._as_warp(values, wp.float32, (rows, columns), name)
            if arrays[name].device != self._particle_offsets.device:
                raise ValueError(f"MPM material {name!r} must be on device {self.device}.")

        model = self._backend_manager.backend.model
        for name, values in arrays.items():
            if name == "density":
                kernel, outputs = scatter_density, [model.particle_mass, model.particle_inv_mass]
                inputs = [values, selection, self._particle_offsets, model.particle_radius]
            else:
                kernel, outputs = scatter_particles, [getattr(model.mpm, name)]
                inputs = [values, selection, self._particle_offsets, False]
            wp.launch(
                kernel, dim=(rows, self._particles_per_object), inputs=inputs, outputs=outputs, device=self.device
            )
        self._backend_manager.add_model_change(ModelFlags.PARTICLE_PROPERTIES)

    def _as_warp(self, data, dtype, shape: tuple[int, int], name: str) -> wp.array:
        """Validate user data and return it as a Warp array of ``dtype``."""
        if isinstance(data, ProxyArray):
            data = data.warp
        self.assert_shape_and_dtype(data, shape, dtype, name)
        if isinstance(data, torch.Tensor):
            # Scalar material columns may be strided. Only vector components need adjacent storage.
            data = wp.from_torch(data if dtype == wp.float32 else data.contiguous(), dtype=dtype)
        return data

    def _initialize_impl(self):
        expression = re.compile(self.cfg.prim_path + _SIMULATION_POINTS_SUFFIX)
        ranges = [
            value for path, value in self._backend_manager.backend.particle_ranges.items() if expression.fullmatch(path)
        ]
        if not ranges:
            raise RuntimeError(f"No imported MPM particles match '{self.cfg.prim_path}'.")
        offsets, counts = zip(*ranges, strict=True)
        if len(set(counts)) != 1:
            raise ValueError(f"MPM instances at '{self.cfg.prim_path}' must have equal particle counts.")
        self._num_instances, self._particles_per_object = len(ranges), counts[0]

        logger.info(
            "Newton MPM object initialized at '%s': %d instances x %d particles.",
            self.cfg.prim_path,
            self._num_instances,
            self._particles_per_object,
        )

        self._particle_offsets = wp.array(offsets, dtype=wp.int32, device=self.device)
        self._particle_mask = None
        self._data = MPMObjectData(
            particle_offsets=self._particle_offsets,
            particles_per_object=self._particles_per_object,
            num_instances=self._num_instances,
            device=self.device,
            backend_manager=self._backend_manager,
        )
        self._create_buffers()
        self.update(0.0)

    def _create_buffers(self):
        self._ALL_INDICES = wp.array(np.arange(self._num_instances, dtype=np.int32), device=self.device)
        self._ALL_ENV_MASK = wp.ones((self._num_instances,), dtype=wp.bool, device=self.device)

        state = self._backend_manager.backend.state_0
        if state is None or state.particle_q is None or state.particle_qd is None:
            raise RuntimeError("Cannot initialize MPMObject buffers before Newton particle state exists.")

        shape = (self._num_instances, self._particles_per_object)
        default_state = wp.empty(shape, dtype=vec6f, device=self.device)
        wp.launch(
            gather_particle_state,
            dim=shape,
            inputs=[state.particle_q, state.particle_qd, self._particle_offsets],
            outputs=[default_state],
            device=self.device,
        )
        self._data.default_nodal_state_w = ProxyArray(default_state)
        self._data.default_particle_state_w = self._data.default_nodal_state_w

    def _resolve_env_ids(self, env_ids):
        return resolve_1d_indices(resolve_ids(ids=env_ids, all_ids=self._ALL_INDICES))

    def _resolve_mask(self, mask: wp.array | torch.Tensor | None) -> wp.array:
        return resolve_1d_mask(mask=mask, all_mask=self._ALL_ENV_MASK)

    def _iter_particle_states(self):
        """Yield the Newton states whose particle arrays must receive writes."""
        state_0 = self._backend_manager.backend.state_0
        state_1 = self._backend_manager.backend.state_1
        yield state_0
        if state_1 is not None and state_1 is not state_0:
            yield state_1

    def _invalidate_caches(self, pos: bool = False, vel: bool = False) -> None:
        """Invalidate gathered data buffers after a particle write and flag the render sync."""
        if pos:
            self._data._nodal_pos_w.timestamp = -1.0
            self._data._root_pos_w.timestamp = -1.0
        if vel:
            self._data._nodal_vel_w.timestamp = -1.0
            self._data._root_vel_w.timestamp = -1.0
        self._data._nodal_state_w.timestamp = -1.0
        self._backend_manager._mark_particles_dirty()

    def _set_debug_vis_impl(self, debug_vis: bool):
        raise NotImplementedError("Debug visualization is not implemented for MPMObject.")

    def _debug_vis_callback(self, event):
        raise NotImplementedError("Debug visualization is not implemented for MPMObject.")
