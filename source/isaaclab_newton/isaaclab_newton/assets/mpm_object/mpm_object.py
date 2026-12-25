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
from isaaclab_newton.sim.spawners.mpm.streaming import StreamingMPMGridCfg, sample_particle_tile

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
    def streaming_pool(self):
        """Newton's streaming pool of this object, or None without :attr:`MPMObjectCfg.streaming`.

        The pool exists once the solver is initialized.
        """
        return self._streaming_pool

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
        """Reset selected particle instances to their default particle state.

        A streaming pool forgets the sand it kept for the selected environments and places their pools anew.
        """
        if env_mask is not None:
            self.write_nodal_state_to_sim_mask(self.data.default_nodal_state_w.warp, env_mask=env_mask)
        else:
            self.write_nodal_state_to_sim_index(self.data.default_nodal_state_w.warp, env_ids=env_ids, full_data=True)
        if self._streaming_pool is not None:
            # Newton's mask has one entry per environment and a last one for global entities.
            selected = np.zeros(self._num_instances + 1, dtype=bool)
            if env_mask is not None:
                selected[:-1] = self._resolve_mask(env_mask).numpy()
            elif env_ids is None or isinstance(env_ids, slice):
                selected[:-1][slice(None) if env_ids is None else env_ids] = True
            else:
                selected[:-1][torch.as_tensor(env_ids).cpu().numpy()] = True
            self._streaming_pool.reset(wp.array(selected, dtype=wp.bool, device=self.device))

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
        self._streaming_pool = None
        if self.cfg.streaming is not None:
            # The solver is built after the assets; the pool is created once it exists.
            self._backend_manager.register_solver_init_callback(self._create_streaming_pool)

    def _create_streaming_pool(self) -> None:
        """Make the object's particles a pool that follows the anchor bodies of :attr:`MPMObjectCfg.streaming`.

        The pool is recycled before every solver substep and its kinematic ring is pinned after every step;
        both hooks are graph-safe and stay registered with the backend.

        Raises:
            RuntimeError: The Newton build has no particle streaming, or the scene does not have exactly one
                implicit MPM solver.
            ValueError: The solver holds other particles, an anchor body is missing or ambiguous, no shape
                matches the surface prim path, a tile cache lacks its spawner, or Newton rejects the settings.
        """
        # Imported here because the physics package imports the assets.
        from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers  # noqa: PLC0415

        cfg = self.cfg.streaming
        cfg.validate()
        manager = self._backend_manager
        backend = manager.backend
        model = backend.model
        solvers = implicit_mpm_solvers(backend.solver)
        if len(solvers) != 1:
            raise RuntimeError(f"A streaming pool needs exactly one implicit MPM solver; the scene has {len(solvers)}.")
        solver = solvers[0]
        if not hasattr(solver, "set_particle_streaming"):
            raise RuntimeError("Particle streaming requires a Newton build that provides set_particle_streaming().")
        if self._num_instances * self._particles_per_object != model.particle_count:
            raise ValueError(
                f"A streaming pool takes all particles of its solver, but '{self.cfg.prim_path}' holds"
                f" {self._num_instances * self._particles_per_object} of {model.particle_count}."
            )
        # A coupled solver steps the pool's particles in one of its entries; the pool reads that entry's state.
        coupled = solver is not backend.solver
        state = backend.state_0
        if coupled:
            entry = next(name for name in backend.solver.entry_names() if backend.solver.solver(name) is solver)
            state = backend.solver.entry_state(entry, phase="input")

        names = [cfg.tracked_body_names] if isinstance(cfg.tracked_body_names, str) else list(cfg.tracked_body_names)
        cache = None
        if cfg.particle_cache is None:
            if len(names) != 1:
                raise ValueError("A streaming pool without a tile cache follows exactly one anchor body.")
            body_indices = self._world_body_indices(model, names[0])
        else:
            if not isinstance(self.cfg.spawn, StreamingMPMGridCfg):
                raise ValueError("A tile cache needs particles spawned with StreamingMPMGridCfg.")
            # One row per environment, one column per anchor.
            body_indices = list(zip(*(self._world_body_indices(model, name) for name in names), strict=True))
            template, _, radius = sample_particle_tile(self.cfg.spawn)
            cache = {
                "depth": self.cfg.spawn.upper[2] - self.cfg.spawn.lower[2],
                "tile_template": template,
                "tile_radius": radius,
                "max_cached_particles_per_world": cfg.particle_cache.max_cached_particles_per_env,
                "max_visited_tiles_per_world": cfg.particle_cache.max_visited_tiles_per_env,
                "settle_time_s": cfg.particle_cache.settle_time_s,
                "settle_speed": cfg.particle_cache.settle_speed,
                "settle_dt": backend.solver_dt,
            }
            if cfg.particle_cache.cache_property is not None:
                cache["cache_property"] = list(cfg.particle_cache.cache_property)
        surface_shapes = [
            index for index, label in enumerate(model.shape_label) if re.fullmatch(cfg.surface_prim_path, label)
        ]
        if not surface_shapes:
            raise ValueError(f"StreamingCfg.surface_prim_path matches no collision shape: {cfg.surface_prim_path!r}.")
        # The pools start at the environment origins, on the surface at the object's spawn height.
        plan = self._sim.get_clone_plan()
        origins = np.zeros((self._num_instances, 3), dtype=np.float32)
        if plan is not None and plan.positions is not None:
            origins[:] = np.asarray(plan.positions, dtype=np.float32)
        backend.invalidate_graph()
        pool = solver.set_particle_streaming(
            state,
            body_indices=body_indices,
            size=cfg.patch_size,
            margin=cfg.patch_margin,
            tile_size=cfg.tile_size,
            surface_shapes=surface_shapes,
            world_origins=origins,
            spawn_heights=origins[:, 2] + self.cfg.init_state.pos[2],
            model=model if coupled else None,
            particle_cache=cache,
        )
        # Place the initial pools before the first step, then recycle inside the captured step.
        pool.update(backend.state_0)
        pool.check_status()
        manager.register_state_force_callback(pool.update)
        manager.register_post_step_callback(lambda: pool.post_step(manager.backend.state_0))
        self._streaming_pool = pool

    @staticmethod
    def _world_body_indices(model, name: str) -> list[int]:
        """Return the one body with this leaf name in each world, ordered by world."""
        body_worlds = model.body_world.numpy()
        indices = []
        for world in range(model.world_count):
            matches = [
                index
                for index, label in enumerate(model.body_label)
                if body_worlds[index] == world and label and label.rsplit("/", 1)[-1] == name
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name!r} body in environment {world}, got {matches}.")
            indices.append(matches[0])
        return indices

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
