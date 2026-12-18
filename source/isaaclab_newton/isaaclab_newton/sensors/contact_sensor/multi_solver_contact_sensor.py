# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import mujoco_warp as mjw
import numpy as np
import warp as wp

from isaaclab_newton.physics import MJWarpSolver
from isaaclab_newton.physics.coupling import CouplerCfg, coupling_body_wrenches
from isaaclab_newton.physics.newton_backend import _compile_label_pattern

from .contact_sensor import ContactSensor
from .multi_solver_contact_sensor_cfg import MultiSolverContactSensorCfg
from .multi_solver_contact_sensor_data import MultiSolverContactSensorData


@wp.kernel
def _add_coupling_forces(
    sensor_bodies: wp.array(dtype=wp.int32),
    sensor_coupled_solver: wp.array(dtype=wp.int32),
    body_wrenches: wp.array(dtype=wp.spatial_vector),
    solver_forces: wp.array2d(dtype=wp.vec3f),
):
    """Add the coupling force on each sensor's body to the solver that does not own the body."""
    sensor = wp.tid()
    solver = sensor_coupled_solver[sensor]
    if solver >= 0:
        solver_forces[sensor, solver] += wp.spatial_top(body_wrenches[sensor_bodies[sensor]])


@wp.kernel
def _add_mjwarp_contact_forces(
    contact_count: wp.array(dtype=wp.int32),
    contact_world: wp.array(dtype=wp.int32),
    contact_geom: wp.array(dtype=wp.vec2i),
    geom_to_shape: wp.array2d(dtype=wp.int32),
    shape_body: wp.array(dtype=wp.int32),
    body_sensor: wp.array(dtype=wp.int32),
    contact_wrenches: wp.array(dtype=wp.spatial_vector),
    solver: int,
    solver_forces: wp.array2d(dtype=wp.vec3f),
):
    """Add the force of each MJWarp contact to the sensors of the two bodies it acts on."""
    contact = wp.tid()
    if contact >= contact_count[0]:
        return
    force = wp.spatial_top(contact_wrenches[contact])
    for side in range(2):
        shape = geom_to_shape[contact_world[contact], contact_geom[contact][side]]
        if shape < 0 or shape_body[shape] < 0:
            continue
        sensor = body_sensor[shape_body[shape]]
        if sensor >= 0:
            # the contact wrench acts on the second geometry; the first one receives its reaction
            wp.atomic_add(solver_forces, sensor, solver, float(2 * side - 1) * force)


@wp.kernel
def _store_solver_forces(
    env_mask: wp.array(dtype=wp.bool),
    solver_forces: wp.array2d(dtype=wp.vec3f),
    total_force: wp.array(dtype=wp.vec3f),
    solver_forces_w: wp.array3d(dtype=wp.vec3f),
):
    """Sum the solvers' forces into each sensor's total force and store them for the updated environments."""
    env, sensor = wp.tid()
    row = env * solver_forces_w.shape[1] + sensor
    total = wp.vec3f(0.0)
    for solver in range(solver_forces.shape[1]):
        total += solver_forces[row, solver]
        if env_mask[env]:
            solver_forces_w[env, sensor, solver] = solver_forces[row, solver]
    total_force[row] = total


@wp.kernel
def _reset_solver_forces(env_mask: wp.array(dtype=wp.bool), solver_forces_w: wp.array3d(dtype=wp.vec3f)):
    env, sensor, solver = wp.tid()
    if env_mask[env]:
        solver_forces_w[env, sensor, solver] = wp.vec3f(0.0)


@dataclass
class _MJWarpContacts:
    """An MJWarp solver of the coupled solver, with the buffers to read its contact forces."""

    solver: object
    solver_index: int
    contact_ids: wp.array
    contact_wrenches: wp.array


@dataclass
class _SolverForceView:
    """The part of Newton's contact sensor that :class:`ContactSensor` reads, filled from the solvers' forces."""

    sensing_indices: list[int]
    total_force: wp.array
    total_force_friction: wp.array
    sensing_type: str = "body"
    counterpart_type: str | None = None
    counterpart_indices: list[list[int]] = field(default_factory=list)
    force_matrix: wp.array | None = None


class MultiSolverContactSensor(ContactSensor):
    """A contact sensor for bodies that several solvers act on.

    A coupled solver (:class:`~isaaclab_newton.physics.coupling.CouplerCfg`) lets several solvers act on
    each other: bodies of one solver touch the rigid ground of their own solver and the material of another,
    such as sand or snow of an MPM solver, or cloth, cables and soft bodies of a VBD solver. Newton's coupled
    solvers do not report contact forces, so :class:`ContactSensor` cannot be used with them.

    This sensor reports the force that each solver of the coupled solver puts on each of its bodies
    (:attr:`MultiSolverContactSensorData.solver_forces_w`, in the order of :attr:`solver_names`):

    * from the solver that owns the body, the force of that solver's own contacts, such as a foot on rigid
      ground. It is read from MJWarp solvers; other solvers report no force for their own contacts.
    * from the other solver, the force it puts on the body through the coupling: the proxy feedback of a
      proxy coupler, or the contacts between entries of an ADMM coupler.

    The net force is the sum over the solvers. Its history and the air and contact times follow from it, so
    terms written for a contact sensor work on a coupled solver without change, also where some environments
    hold a material and others only rigid ground.

    The sensor reports one force for each body and solver. The force therefore counts as normal force, has
    no contact point, and cannot be split by filter object. The coupled solver must have two entries.
    """

    cfg: MultiSolverContactSensorCfg
    """The configuration parameters."""

    def __init__(self, cfg: MultiSolverContactSensorCfg, sim):
        super().__init__(cfg, sim)
        self._data: MultiSolverContactSensorData = MultiSolverContactSensorData()
        self._solver_names: list[str] = []

    @property
    def solver_names(self) -> list[str]:
        """Ordered names of the solvers: the entry names of the coupled solver."""
        return self._solver_names

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        super().reset(env_ids, env_mask)
        wp.launch(
            _reset_solver_forces,
            dim=self._data._solver_forces_w.shape,
            inputs=[self._resolve_indices_and_mask(env_ids, env_mask)],
            outputs=[self._data._solver_forces_w],
            device=self._device,
        )

    def _create_contact_view(self) -> _SolverForceView:
        solver_cfg = self._backend_manager.backend.cfg.solver_cfg
        if not isinstance(solver_cfg, CouplerCfg):
            raise RuntimeError("MultiSolverContactSensor requires a coupled solver (CouplerCfg).")
        if len(solver_cfg.entries) != 2:
            raise RuntimeError("MultiSolverContactSensor requires a coupled solver with two entries.")
        if self.cfg.sensor_shape_prim_expr or self._generate_force_matrix:
            raise RuntimeError("MultiSolverContactSensor senses whole bodies and does not support filter objects.")
        self._solver_names = [entry.name for entry in solver_cfg.entries]
        pattern = _compile_label_pattern(self.cfg.prim_path)
        bodies = [
            index
            for index, label in enumerate(self._backend_manager.backend.model.body_label)
            if pattern.fullmatch(label)
        ]
        self._sensor_bodies = wp.array(bodies, dtype=wp.int32, device=self._device)
        body_sensor = np.full(self._backend_manager.backend.model.body_count, -1, dtype=np.int32)
        body_sensor[bodies] = np.arange(len(bodies), dtype=np.int32)
        self._body_sensor = wp.array(body_sensor, dtype=wp.int32, device=self._device)
        self._solver_forces = wp.zeros((len(bodies), 2), dtype=wp.vec3f, device=self._device)
        # the solvers are built after the sensors, so they are looked up on the first update
        self._sensor_coupled_solver: wp.array | None = None
        return _SolverForceView(
            sensing_indices=bodies,
            total_force=wp.zeros(len(bodies), dtype=wp.vec3f, device=self._device),
            total_force_friction=wp.zeros(len(bodies), dtype=wp.vec3f, device=self._device),
        )

    def _create_buffers(self):
        super()._create_buffers()
        self._data._solver_forces_w = wp.zeros(
            (self._num_envs, self._num_sensors, 2), dtype=wp.vec3f, device=self._device
        )
        self._data._solver_forces_w_ta = None

    def _find_solvers(self):
        """Find the solver that couples to each sensor's body and the MJWarp solvers with their contact buffers."""
        coupler = self._backend_manager.backend.solver_ops
        body_solver = np.full(self._body_sensor.shape[0], -1, dtype=np.int32)
        for index, name in enumerate(self._solver_names):
            body_solver[coupler.entry_bodies[name]] = index
        owner = body_solver[self._sensor_bodies.numpy()]
        self._sensor_coupled_solver = wp.array(np.where(owner >= 0, 1 - owner, -1), dtype=wp.int32, device=self._device)
        self._mjwarp_contacts = []
        for index, name in enumerate(self._solver_names):
            entry = coupler.entries[name]
            if isinstance(entry, MJWarpSolver) and not entry.cfg.use_mujoco_cpu:
                capacity = entry.native.mjw_data.contact.geom.shape[0]
                self._mjwarp_contacts.append(
                    _MJWarpContacts(
                        solver=entry.native,
                        solver_index=index,
                        contact_ids=wp.array(np.arange(capacity, dtype=np.int32), device=self._device),
                        contact_wrenches=wp.zeros(capacity, dtype=wp.spatial_vector, device=self._device),
                    )
                )

    def _update_buffers_impl(self, env_mask: wp.array):
        if self._sensor_coupled_solver is None:
            self._find_solvers()
        self._solver_forces.zero_()
        for body_wrenches in coupling_body_wrenches(self._backend_manager.backend.solver):
            wp.launch(
                _add_coupling_forces,
                dim=self._sensor_bodies.shape[0],
                inputs=[self._sensor_bodies, self._sensor_coupled_solver, body_wrenches],
                outputs=[self._solver_forces],
                device=self._device,
            )
        for contacts in self._mjwarp_contacts:
            solver = contacts.solver
            mjw.contact_force(solver.mjw_model, solver.mjw_data, contacts.contact_ids, True, contacts.contact_wrenches)
            wp.launch(
                _add_mjwarp_contact_forces,
                dim=contacts.contact_ids.shape[0],
                inputs=[
                    solver.mjw_data.nacon,
                    solver.mjw_data.contact.worldid,
                    solver.mjw_data.contact.geom,
                    solver.mjc_geom_to_newton_shape,
                    solver.model.shape_body,
                    self._body_sensor,
                    contacts.contact_wrenches,
                    contacts.solver_index,
                ],
                outputs=[self._solver_forces],
                device=self._device,
            )
        wp.launch(
            _store_solver_forces,
            dim=(self._num_envs, self._num_sensors),
            inputs=[env_mask, self._solver_forces],
            outputs=[self._newton_total_force_view, self._data._solver_forces_w],
            device=self._device,
        )
        super()._update_buffers_impl(env_mask)
