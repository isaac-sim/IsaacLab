# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import newton
import numpy as np
import torch
import warp as wp

from isaaclab.assets.deformable_object.base_deformable_object import BaseDeformableObject
from isaaclab.physics import OwnedCallback
from isaaclab.utils.warp import ProxyArray
from isaaclab.utils.warp.memory import resolve_1d_indices, resolve_1d_mask, resolve_ids

from isaaclab_newton.sim.spawners.mpm.mpm import _SIMULATION_POINTS_SUFFIX

from .kernels import (
    compute_particle_state_w,
    gather_particles_vec3f,
    scatter_particles_state_vec6f_index,
    scatter_particles_state_vec6f_mask,
    scatter_particles_vec3f_index,
    scatter_particles_vec3f_mask,
    vec6f,
)
from .mpm_object_data import MPMObjectData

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
        self._scatter_to_sim_index(
            nodal_state,
            env_ids,
            full_data,
            vec6f,
            scatter_particles_state_vec6f_index,
            ("particle_q", "particle_qd"),
            "nodal_state",
        )
        self._invalidate_caches(pos=True, vel=True)

    def write_nodal_pos_to_sim_index(
        self,
        nodal_pos: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        self._scatter_to_sim_index(
            nodal_pos, env_ids, full_data, wp.vec3f, scatter_particles_vec3f_index, ("particle_q",), "nodal_pos"
        )
        self._invalidate_caches(pos=True)

    def write_nodal_velocity_to_sim_index(
        self,
        nodal_vel: torch.Tensor | wp.array | ProxyArray,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        full_data: bool = False,
    ) -> None:
        self._scatter_to_sim_index(
            nodal_vel, env_ids, full_data, wp.vec3f, scatter_particles_vec3f_index, ("particle_qd",), "nodal_vel"
        )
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
        self._scatter_to_sim_mask(
            nodal_state,
            env_mask,
            vec6f,
            scatter_particles_state_vec6f_mask,
            ("particle_q", "particle_qd"),
            "nodal_state",
        )
        self._invalidate_caches(pos=True, vel=True)

    def write_nodal_pos_to_sim_mask(
        self,
        nodal_pos: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        self._scatter_to_sim_mask(
            nodal_pos, env_mask, wp.vec3f, scatter_particles_vec3f_mask, ("particle_q",), "nodal_pos"
        )
        self._invalidate_caches(pos=True)

    def write_nodal_velocity_to_sim_mask(
        self,
        nodal_vel: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        self._scatter_to_sim_mask(
            nodal_vel, env_mask, wp.vec3f, scatter_particles_vec3f_mask, ("particle_qd",), "nodal_vel"
        )
        self._invalidate_caches(vel=True)

    def write_nodal_kinematic_target_to_sim_mask(
        self,
        targets: torch.Tensor | wp.array | ProxyArray,
        env_mask: wp.array | torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError("MPMObject does not support deformable kinematic targets.")

    write_particle_state_to_sim_index = write_nodal_state_to_sim_index
    write_particle_pos_to_sim_index = write_nodal_pos_to_sim_index
    write_particle_velocity_to_sim_index = write_nodal_velocity_to_sim_index
    write_particle_state_to_sim_mask = write_nodal_state_to_sim_mask
    write_particle_pos_to_sim_mask = write_nodal_pos_to_sim_mask
    write_particle_velocity_to_sim_mask = write_nodal_velocity_to_sim_mask

    def _scatter_to_sim_index(self, data, env_ids, full_data: bool, dtype, kernel, targets, name: str) -> None:
        """Scatter per-environment particle data into the Newton state arrays in ``targets``."""
        env_ids = self._resolve_env_ids(env_ids)
        num_rows = self.num_instances if full_data else env_ids.shape[0]
        data = self._as_warp(data, dtype, (num_rows, self._particles_per_object), name)
        for state in self._iter_particle_states():
            wp.launch(
                kernel,
                dim=(env_ids.shape[0], self._particles_per_object),
                inputs=[data, env_ids, self._particle_offsets, full_data],
                outputs=[getattr(state, target) for target in targets],
                device=self.device,
            )

    def _scatter_to_sim_mask(self, data, env_mask, dtype, kernel, targets, name: str) -> None:
        """Scatter masked per-environment particle data into the Newton state arrays in ``targets``."""
        env_mask = self._resolve_mask(env_mask)
        data = self._as_warp(data, dtype, (env_mask.shape[0], self._particles_per_object), name)
        for state in self._iter_particle_states():
            wp.launch(
                kernel,
                dim=(env_mask.shape[0], self._particles_per_object),
                inputs=[data, env_mask, self._particle_offsets],
                outputs=[getattr(state, target) for target in targets],
                device=self.device,
            )

    def _as_warp(self, data, dtype, shape: tuple[int, int], name: str) -> wp.array:
        """Validate user data and return it as a Warp array of ``dtype``."""
        if isinstance(data, ProxyArray):
            data = data.warp
        self.assert_shape_and_dtype(data, shape, dtype, name)
        if isinstance(data, torch.Tensor):
            data = wp.from_torch(data.contiguous(), dtype=dtype)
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
        self._data = MPMObjectData(
            particle_offsets=self._particle_offsets,
            particles_per_object=self._particles_per_object,
            num_instances=self._num_instances,
            device=self.device,
            backend_manager=self._backend_manager,
        )
        self._create_buffers()
        self.update(0.0)
        self._surface_renderer = None
        if self.cfg.spawn.visible and self.cfg.spawn.visual_surface is not None:
            self._sim.add_pre_render_callback(
                f"mpm_particle_surface:{self.cfg.prim_path}", OwnedCallback(self._update_surface, weakref.ref(self))
            )

    def _update_surface(self, _event=None) -> None:
        """Reconstruct the material's surface and hand it to the visualizers, in place of its particles."""
        if self._surface_renderer is None:
            from isaaclab_visualizers.newton import NewtonGLVisualizer, ParticleSurfaceRenderer  # noqa: PLC0415

            if not any(isinstance(visualizer, NewtonGLVisualizer) for visualizer in self._sim.visualizers):
                return
            model = self._backend_manager.backend.model
            surface = newton.geometry.ParticleSurface(
                voxel_size=self.cfg.spawn.visual_surface.voxel_size,
                kernel_radius=self.cfg.spawn.visual_surface.kernel_radius,
                threshold=self.cfg.spawn.visual_surface.threshold,
                anisotropic=self.cfg.spawn.visual_surface.anisotropic,
                field_smooth_iterations=self.cfg.spawn.visual_surface.field_smooth_iterations,
                mesh_smooth_iterations=self.cfg.spawn.visual_surface.mesh_smooth_iterations,
                max_grid_cells=self.cfg.spawn.visual_surface.max_grid_cells,
                world_count=max(model.world_count, 1),
                device=model.device,
            )
            # the surface is reconstructed from this object's particles only
            mask = np.zeros(model.particle_count, dtype=bool)
            mask[(self._particle_offsets.numpy()[:, None] + np.arange(self._particles_per_object)).ravel()] = True
            self._surface_renderer = ParticleSurfaceRenderer(
                self._sim.visualizers,
                surface,
                path="/Visuals/particle_surface" + re.sub(r"[^A-Za-z0-9_]", "_", self.cfg.prim_path),
                particle_mask=wp.array(mask, dtype=wp.bool, device=model.device),
                color=tuple(self.cfg.spawn.visual_surface.color),
                opacity=self.cfg.spawn.visual_surface.opacity,
                roughness=self.cfg.spawn.visual_surface.roughness,
                use_cuda_graph=self.cfg.spawn.visual_surface.max_grid_cells is not None,
                backend_manager=self._backend_manager,
            )
            for visualizer in self._sim.visualizers:
                if hasattr(visualizer, "set_particles_visible"):
                    visualizer.set_particles_visible(False)
        self._surface_renderer.update()

    def _create_buffers(self):
        self._ALL_INDICES = wp.array(np.arange(self._num_instances, dtype=np.int32), device=self.device)
        self._ALL_ENV_MASK = wp.ones((self._num_instances,), dtype=wp.bool, device=self.device)

        state = self._backend_manager.backend.state_0
        if state is None or state.particle_q is None or state.particle_qd is None:
            raise RuntimeError("Cannot initialize MPMObject buffers before Newton particle state exists.")

        default_pos = wp.zeros((self._num_instances, self._particles_per_object), dtype=wp.vec3f, device=self.device)
        default_vel = wp.zeros((self._num_instances, self._particles_per_object), dtype=wp.vec3f, device=self.device)
        default_state = wp.zeros((self._num_instances, self._particles_per_object), dtype=vec6f, device=self.device)
        wp.launch(
            gather_particles_vec3f,
            dim=(self._num_instances, self._particles_per_object),
            inputs=[state.particle_q, self._particle_offsets],
            outputs=[default_pos],
            device=self.device,
        )
        wp.launch(
            gather_particles_vec3f,
            dim=(self._num_instances, self._particles_per_object),
            inputs=[state.particle_qd, self._particle_offsets],
            outputs=[default_vel],
            device=self.device,
        )
        wp.launch(
            compute_particle_state_w,
            dim=(self._num_instances, self._particles_per_object),
            inputs=[default_pos, default_vel],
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
            self._data._particle_pos_w.timestamp = -1.0
            self._data._root_pos_w.timestamp = -1.0
        if vel:
            self._data._particle_vel_w.timestamp = -1.0
            self._data._root_vel_w.timestamp = -1.0
        self._data._particle_state_w.timestamp = -1.0
        self._backend_manager._mark_particles_dirty()

    def _set_debug_vis_impl(self, debug_vis: bool):
        raise NotImplementedError("Debug visualization is not implemented for MPMObject.")

    def _debug_vis_callback(self, event):
        raise NotImplementedError("Debug visualization is not implemented for MPMObject.")
