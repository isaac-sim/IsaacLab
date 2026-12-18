# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import warp as wp
from newton.sensors import SensorContact
from newton.solvers import SolverBase

from isaaclab_newton.physics.coupling import CouplerCfg, coupling_body_wrenches
from isaaclab_newton.physics.newton_backend import _compile_label_pattern

from .contact_sensor import ContactSensor
from .multi_solver_contact_sensor_cfg import MultiSolverContactSensorCfg
from .multi_solver_contact_sensor_data import MultiSolverContactSensorData


@wp.kernel
def _add_coupling_forces(
    sensor_bodies: wp.array(dtype=wp.int32),
    sensor_source: wp.array(dtype=wp.int32),
    body_wrenches: wp.array(dtype=wp.spatial_vector),
    solver_forces: wp.array2d(dtype=wp.vec3f),
):
    """Add the coupling force on each sensor's body to the solver that is not the body's source solver."""
    sensor = wp.tid()
    if sensor_source[sensor] >= 0:
        solver_forces[sensor, 1 - sensor_source[sensor]] += wp.spatial_top(body_wrenches[sensor_bodies[sensor]])


@wp.kernel
def _add_source_contact_forces(
    row_sensors: wp.array(dtype=wp.int32),
    sensor_source: wp.array(dtype=wp.int32),
    solver: int,
    contact_force: wp.array(dtype=wp.vec3),
    solver_forces: wp.array2d(dtype=wp.vec3f),
):
    """Add a solver's contact force on each sensor's body, for the bodies whose source solver it is."""
    row = wp.tid()
    sensor = row_sensors[row]
    if sensor_source[sensor] == solver:
        solver_forces[sensor, solver] += contact_force[row]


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
class _SourceContacts:
    """A source solver that reports contact forces, with Newton's sensor for them."""

    solver_index: int
    sensor: SensorContact
    row_sensors: wp.array
    observables: SolverBase.Observables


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
    each other: bodies of one solver touch the rigid ground of that solver and the material of another,
    such as sand or snow of an MPM solver, or cloth, cables and soft bodies of a VBD solver. Newton's coupled
    solvers do not report contact forces, so :class:`ContactSensor` cannot be used with them.

    This sensor reports the force that each solver of the coupled solver puts on each of its bodies
    (:attr:`MultiSolverContactSensorData.solver_forces_w`, in the order of :attr:`solver_names`):

    * from the body's source solver (the solver that owns and moves the body), the force of the contacts
      that this solver resolves, such as a foot on rigid ground. It is zero for a solver that does not report
      contact forces.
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
        self._body_pattern = _compile_label_pattern(self.cfg.prim_path)
        bodies = [
            index
            for index, label in enumerate(self._backend_manager.backend.model.body_label)
            if self._body_pattern.fullmatch(label)
        ]
        self._sensor_bodies = wp.array(bodies, dtype=wp.int32, device=self._device)
        self._solver_forces = wp.zeros((len(bodies), 2), dtype=wp.vec3f, device=self._device)
        self._backend_manager.register_solver_init_callback(self._find_solvers, owner=self)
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
        """Find the source solver of each sensor's body and ask the source solvers for their contact forces."""
        backend = self._backend_manager.backend
        coupler = backend.solver_ops
        bodies = self._sensor_bodies.numpy()
        body_solver = np.full(backend.model.body_count, -1, dtype=np.int32)
        for index, name in enumerate(self._solver_names):
            body_solver[coupler.entry_bodies[name]] = index
        self._sensor_source = wp.array(body_solver[bodies], dtype=wp.int32, device=self._device)
        label_sensors = {backend.model.body_label[body]: sensor for sensor, body in enumerate(bodies)}
        self._source_contacts = []
        for index, name in enumerate(self._solver_names):
            # an entry's model holds only a part of the bodies, with indices that differ from the full model's
            view = backend.solver.view(name)
            if not label_sensors.keys() & set(view.body_label):
                continue
            observables = coupler.request_entry_contact_forces(name, backend.contacts)
            if observables is not None:
                sensor = SensorContact(view, sensing_bodies=self._body_pattern)
                row_sensors = [label_sensors[view.body_label[body]] for body in sensor.sensing_indices]
                self._source_contacts.append(
                    _SourceContacts(
                        index, sensor, wp.array(row_sensors, dtype=wp.int32, device=self._device), observables
                    )
                )

    def _update_buffers_impl(self, env_mask: wp.array):
        self._solver_forces.zero_()
        for body_wrenches in coupling_body_wrenches(self._backend_manager.backend.solver):
            wp.launch(
                _add_coupling_forces,
                dim=self._sensor_bodies.shape[0],
                inputs=[self._sensor_bodies, self._sensor_source, body_wrenches],
                outputs=[self._solver_forces],
                device=self._device,
            )
        for source in self._source_contacts:
            # the entry's step records the contacts that its forces belong to
            source.sensor.update(None, source.observables.contacts, observables=source.observables)
            wp.launch(
                _add_source_contact_forces,
                dim=source.row_sensors.shape[0],
                inputs=[source.row_sensors, self._sensor_source, source.solver_index, source.sensor.total_force],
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
