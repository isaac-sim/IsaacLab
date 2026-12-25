# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from copy import copy
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from newton import ModelFlags

from isaaclab.assets.deformable_object.base_deformable_object import BaseDeformableObject
from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE, expand_env_regex_ns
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
from .kernels import scatter_density, select_worlds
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
    _streaming_pool = None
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
    def env_ids(self) -> torch.Tensor:
        """Environment that holds each instance. Shape is (num_instances,).

        A scene can give the object to only some of its environments, see
        :attr:`~isaaclab.cloner.CloneCfg.clone_combinations`. The object's data and its write methods are
        indexed by instance; :meth:`instance_ids` converts environment indices.
        """
        return self._env_ids

    def instance_ids(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> torch.Tensor:
        """Return the instances that the selected environments hold; environments without one are skipped.

        Args:
            env_ids: Environment indices. Defaults to None (all environments).
        """
        instance_ids = self._instance_of_env[slice(None) if env_ids is None else env_ids]
        return instance_ids[instance_ids >= 0]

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
        """Restore selected particles, reset their sleep timers and forget their cached tiles."""
        from isaaclab_newton.physics import MPMSolver

        if self._instance_of_env.shape[0] != self._num_instances:
            if env_mask is not None:
                env_mask = wp.from_torch(wp.to_torch(env_mask)[self._env_ids])
            elif env_ids is not None:
                env_ids = self.instance_ids(env_ids)
        selection = self._resolve_mask(env_mask) if env_mask is not None else self._resolve_env_ids(env_ids)
        self._write_nodal_state(self.data.default_nodal_state_w.warp, selection, full_data=True)

        ops = self._backend_manager.backend.solver_ops
        sleeping = isinstance(ops, MPMSolver) and ops.cfg.sleeping
        if sleeping or self._streaming_pool is not None:
            worlds = self._select_worlds(selection)
            if sleeping:
                ops.reset_sleep_timers(worlds)
            if self._streaming_pool is not None:
                self._streaming_pool.reset(worlds)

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
        self._write_nodal_state(nodal_state, self._resolve_env_ids(env_ids), full_data)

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
        self._write_nodal_state(nodal_state, self._resolve_mask(env_mask), full_data=True)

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
                nonpositive or nonfinite density entries keep their masses. A streaming pool requires
                one density per environment so recycled particles inherit the same density.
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

    def _write_nodal_state(
        self, data: torch.Tensor | wp.array | ProxyArray, selection: wp.array, full_data: bool
    ) -> None:
        self._scatter_to_sim(
            data, selection, full_data, vec6f, scatter_particle_state, ("particle_q", "particle_qd"), "nodal_state"
        )
        self._invalidate_caches(pos=True, vel=True)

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
            if name == "density" and self._streaming_pool is not None and values.shape[-1] != 1:
                raise ValueError("Streaming requires one density per environment.")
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
        if "density" in arrays and self._streaming_pool is not None:
            worlds = self._select_worlds(selection, arrays["density"])
            self._streaming_pool.set_dynamic_particle_density(self._pool_density, worlds)
        self._backend_manager.add_model_change(ModelFlags.PARTICLE_PROPERTIES)

    def _select_worlds(self, selection: wp.array, density: wp.array | None = None) -> wp.array:
        # The backend's world mask may already contain pending rigid-body writes.
        backend = self._backend_manager.backend
        if self._world_mask is None:
            self._world_mask = wp.empty_like(backend.world_mask)
        self._world_mask.zero_()
        wp.launch(
            select_worlds,
            dim=selection.shape[0],
            inputs=[selection, self._particle_offsets, backend.model.particle_world, density],
            outputs=[self._world_mask, self._pool_density],
            device=self.device,
        )
        return self._world_mask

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
        model = self._backend_manager.backend.model
        indices = torch.arange(self._num_instances, device=self.device)
        self._env_ids = indices
        self._instance_of_env = indices
        if model.world_count > self._num_instances:
            # A mixed scene may only allocate particles in a subset of its worlds.
            self._env_ids = wp.to_torch(model.particle_world)[wp.to_torch(self._particle_offsets)].long()
            self._instance_of_env = torch.full((model.world_count,), -1, dtype=torch.long, device=self.device)
            self._instance_of_env[self._env_ids] = indices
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
        if self.cfg.streaming is not None:
            # The solver is built after the assets; the pool is created once it exists.
            self._backend_manager.register_solver_init_callback(self._create_streaming_pool, owner=self)

    def _create_streaming_pool(self) -> None:
        """Bind a pool to one MPM solver and recycle its particles before each substep."""
        from newton.solvers.experimental.mpm_activity import (
            ParticleStreaming,
            ParticleStreamingCached,
            surface_meshes_from_shapes,
        )

        from isaaclab_newton.physics import MPMSolver
        from isaaclab_newton.physics.coupling import CouplerSolver

        cfg = self.cfg.streaming
        cfg.validate()
        manager = self._backend_manager
        backend = manager.backend
        model = backend.model
        ops = backend.solver_ops
        entries = ops.entries if isinstance(ops, CouplerSolver) else {None: ops}
        solvers = [(name, entry) for name, entry in entries.items() if isinstance(entry, MPMSolver)]
        if len(solvers) != 1:
            raise RuntimeError(f"A streaming pool needs exactly one implicit MPM solver. Found {len(solvers)}.")
        entry_name, solver = solvers[0]
        if self._num_instances * self._particles_per_object != model.particle_count:
            raise ValueError(
                f"A streaming pool takes all particles of its solver, but '{self.cfg.prim_path}' holds"
                f" {self._num_instances * self._particles_per_object} of {model.particle_count}."
            )
        if entry_name is not None:
            entry = next(item for item in ops.cfg.entries if item.name == entry_name)
            if not entry.all_particles or entry.particles:
                raise ValueError("A streaming MPM entry must own all particles in model order. Set all_particles=True.")
        plan = self._sim.get_clone_plan()
        env_template = DEFAULT_ENV_TEMPLATE if plan is None else plan.env_template
        surface_path = re.compile(expand_env_regex_ns(cfg.surface_prim_path, env_template))
        shapes = [i for i, label in enumerate(model.shape_label) if surface_path.fullmatch(label)]
        if not shapes:
            raise ValueError(f"StreamingCfg.surface_prim_path matches no collision shape: {cfg.surface_prim_path!r}.")
        origins = np.zeros((model.world_count, 3), dtype=np.float32)
        if plan is not None and plan.positions is not None:
            origins[:] = plan.positions
        settings = {
            "model": model,
            "config": solver.native_config,
            "size": cfg.patch_size,
            "margin": cfg.patch_margin,
            "tile_size": cfg.tile_size,
            "surface_mesh": surface_meshes_from_shapes(model, shapes),
            "world_origins": origins,
        }
        names = [cfg.tracked_body_names] if isinstance(cfg.tracked_body_names, str) else cfg.tracked_body_names
        cache = cfg.particle_cache
        if cache is None:
            if len(names) != 1:
                raise ValueError("A streaming pool without a tile cache follows exactly one anchor body.")
            pool = ParticleStreaming(
                **settings,
                body_indices=self._world_body_indices(model, names[0]),
                spawn_heights=origins[:, 2] + self.cfg.init_state.pos[2],
                sleeping=solver._sleeping if solver.cfg.sleeping else None,
            )
        else:
            if solver.cfg.sleeping:
                raise ValueError("The tile cache manages particle activity and cannot be combined with sleeping.")
            if not isinstance(self.cfg.spawn, StreamingMPMGridCfg) or self.cfg.spawn.tile_size != cfg.tile_size:
                raise ValueError("A tile cache requires StreamingMPMGridCfg with the same tile size as the pool.")
            template, _, radius = sample_particle_tile(self.cfg.spawn)
            pool = ParticleStreamingCached(
                **settings,
                body_indices=list(zip(*(self._world_body_indices(model, name) for name in names), strict=True)),
                tile_template=template,
                tile_radius=radius,
                max_cached_particles_per_world=cache.max_cached_particles_per_env,
                max_visited_tiles_per_world=cache.max_visited_tiles_per_env,
                settle_time_s=cache.settle_time_s,
                settle_speed=cache.settle_speed,
                settle_dt=backend.solver_dt,
                cache_property=cache.cache_property,
            )

        def recycle(state):
            if entry_name is not None:
                # The coupled state owns body poses and particles, the MPM entry owns material history.
                state = copy(state)
                state.mpm = backend.solver.entry_state(entry_name, phase="input").mpm
            pool.pre_step(state)
            if entry_name is not None:
                # Only the MPM entry needs the new flags and masses. The coupled notification is not graph-safe.
                view = solver.native.model
                wp.copy(view.particle_flags, model.particle_flags)
                wp.copy(view.particle_mass, model.particle_mass)
                wp.copy(view.particle_inv_mass, model.particle_inv_mass)
            solver.native.notify_model_changed(ModelFlags.PARTICLE_PROPERTIES)

        recycle(backend.state_0)
        pool.check_status()
        manager.register_state_force_callback(recycle, owner=self)
        manager.register_post_solver_substep_callback(
            lambda _contacts, _obs, state, _dt: pool.post_step(state), owner=self
        )
        self._pool_density = wp.empty(model.world_count, dtype=wp.float32, device=self.device)
        solver.streaming_pool = self._streaming_pool = pool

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
        self._world_mask: wp.array | None = None
        self._pool_density: wp.array | None = None
        self._streaming_pool = None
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
