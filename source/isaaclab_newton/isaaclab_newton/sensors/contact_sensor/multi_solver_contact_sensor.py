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
def _add_source_contact_forces(
    row_sensors: wp.array(dtype=wp.int32),
    sensor_source: wp.array(dtype=wp.int32),
    solver: int,
    contact_force: wp.array(dtype=wp.vec3),
    solver_forces: wp.array2d(dtype=wp.vec3f),
):
    """Write the force of the contacts that one solver resolves on the sensed bodies it moves.

    Example: a robot's foot is moved by the rigid solver and stands on rigid ground. The rigid solver resolves
    that contact. This kernel stores the contact force in the foot's row, in the column of the rigid solver.
    Bodies that ``solver`` does not move are skipped: what it does to them is the coupling force.

    Args:
        row_sensors: Sensor of each row of ``contact_force``. Shape is (num_rows,).
        sensor_source: For each sensor, the column of the solver that moves its body. Shape is (num_sensors,).
        solver: Column of the solver that ``contact_force`` comes from.
        contact_force: Total contact force [N] on each body that Newton's contact sensor found in this
            solver's model. Shape is (num_rows,).
        solver_forces: Force [N] on each sensor's body from each solver. Shape is (num_sensors, num_solvers).
    """
    row = wp.tid()
    sensor = row_sensors[row]
    if sensor_source[sensor] == solver:
        solver_forces[sensor, solver] += contact_force[row]


@wp.kernel
def _add_coupling_forces(
    sensor_bodies: wp.array(dtype=wp.int32),
    sensor_source: wp.array(dtype=wp.int32),
    body_wrenches: wp.array(dtype=wp.spatial_vector),
    solver_forces: wp.array2d(dtype=wp.vec3f),
):
    """Write the force that the other solver puts on each sensed body through the coupling.

    Example: a robot's foot is moved by the rigid solver and stands on sand of the MPM solver. The coupled
    solver reports the push of the sand on the foot. This kernel stores that push in the foot's row, in the
    column of the MPM solver.

    Args:
        sensor_bodies: Model index of the body of each sensor. Shape is (num_sensors,).
        sensor_source: For each sensor, the column of the solver that moves its body, or -1 if no solver of
            the coupled solver moves it. Shape is (num_sensors,).
        body_wrenches: Wrench [N, N·m] that the coupling puts on each body of the model, from the coupled
            solver. Shape is (num_bodies,).
        solver_forces: Force [N] on each sensor's body from each of the two solvers. The coupling force is
            added to the column of the solver that does not move the body. Shape is (num_sensors, 2).

    The coupled solver reports one coupling force for each body, summed over the solvers that push it. With
    two solvers it can only come from the other one; with more it could not be assigned to a column.
    """
    sensor = wp.tid()
    if sensor_source[sensor] >= 0:
        solver_forces[sensor, 1 - sensor_source[sensor]] += wp.spatial_top(body_wrenches[sensor_bodies[sensor]])


@wp.kernel
def _update_solver_forces(
    env_mask: wp.array(dtype=wp.bool),
    solver_forces: wp.array2d(dtype=wp.vec3f),
    total_force: wp.array(dtype=wp.vec3f),
    solver_forces_w: wp.array3d(dtype=wp.vec3f),
):
    """Add up the forces from all solvers for each sensor, and write the per-solver forces to the sensor data.

    Args:
        env_mask: Environments whose sensor data is updated in this call. Shape is (num_envs,).
        solver_forces: Force [N] on each sensor's body from each solver. Shape is
            (num_envs * num_sensors, num_solvers).
        total_force: Sum over the solvers, which :class:`ContactSensor` turns into the net force, its history
            and the air and contact times. Shape is (num_envs * num_sensors,).
        solver_forces_w: The sensor data's copy of ``solver_forces``. Shape is
            (num_envs, num_sensors, num_solvers).
    """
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
    """Set the per-solver forces of the reset environments to zero."""
    env, sensor, solver = wp.tid()
    if env_mask[env]:
        solver_forces_w[env, sensor, solver] = wp.vec3f(0.0)


@dataclass
class _SourceContacts:
    """What is needed to read the contact forces of one solver on the sensed bodies it moves."""

    solver_index: int
    """Column of the solver in the per-solver forces."""

    sensor: SensorContact
    """Newton's contact sensor on the solver's part of the model; it adds up the contact forces for each body."""

    row_sensors: wp.array
    """Sensor of each row of the Newton sensor's total force."""

    observables: SolverBase.Observables
    """The solver's outputs; its ``contact_f`` holds the force of each contact of the last step."""


@dataclass
class _SolverForceView:
    """Stand-in for Newton's contact sensor: the fields that :class:`ContactSensor` reads from it.

    :class:`MultiSolverContactSensor` fills ``total_force`` with the sum of the solvers' forces.
    """

    sensing_indices: list[int]
    total_force: wp.array
    total_force_friction: wp.array
    sensing_type: str = "body"
    counterpart_type: str | None = None
    counterpart_indices: list[list[int]] = field(default_factory=list)
    force_matrix: wp.array | None = None


class MultiSolverContactSensor(ContactSensor):
    """A contact sensor for bodies under a coupled solver, where two solvers put force on one body.

    Under a coupled solver (:class:`~isaaclab_newton.physics.coupling.CouplerCfg`) every body is moved by one
    solver, its source solver, and can also be pushed by the other solver. Example: a robot is moved by a
    rigid solver (MJWarp) and walks over rigid ground and over sand of an MPM solver. Then a foot gets

    * a force from the rigid solver, its source solver: the contacts between the foot and the rigid ground,
      which the rigid solver resolves itself;
    * a force from the MPM solver: the push of the sand on the foot. No solver has this as a contact; the
      coupled solver passes it from the MPM solver to the rigid solver (the proxy feedback of a proxy coupler,
      or the contacts between entries of an ADMM coupler).

    Newton's coupled solvers do not report contact forces, so :class:`ContactSensor` cannot be used with them.
    This sensor reports both forces for each of its bodies:

    * :attr:`MultiSolverContactSensorData.solver_forces_w`: the force from each solver, in the order of
      :attr:`solver_names`. The force from a body's source solver is read from that solver's contact forces;
      it is zero if the solver does not report contact forces.
    * :attr:`MultiSolverContactSensorData.net_forces_w`: their sum. The history and the air and contact times
      follow from the sum, so terms written for a contact sensor work on a coupled solver without change.

    The sensor reports one force for each body and solver. The force therefore counts as normal force, has no
    contact point, and cannot be split by filter object.

    The coupled solver must have two entries. It reports the coupling force on a body as one sum, which can
    be assigned to a solver only when there is one other solver.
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
        """Look up which solver moves each sensed body and ask those solvers to report their contact forces.

        Runs once, when the coupled solver has been built.
        """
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
            _update_solver_forces,
            dim=(self._num_envs, self._num_sensors),
            inputs=[env_mask, self._solver_forces],
            outputs=[self._newton_total_force_view, self._data._solver_forces_w],
            device=self._device,
        )
        super()._update_buffers_impl(env_mask)
