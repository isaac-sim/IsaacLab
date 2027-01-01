# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

import numpy as np
import warp as wp
from newton.sensors import SensorContact
from newton.solvers import SolverBase
from newton.solvers.experimental.coupled import SolverCoupledADMM

from isaaclab.utils.warp.memory import make_masked_fill

from ...physics.coupling import CouplerAdmmCfg, CouplerCfg, coupling_body_wrenches
from .contact_sensor import ContactSensor
from .multi_solver_contact_sensor_cfg import MultiSolverContactSensorCfg
from .multi_solver_contact_sensor_data import MultiSolverContactSensorData


class MultiSolverContactSensor(ContactSensor):
    """Measure forces on bodies owned by a two-entry coupled solver.

    The source solver contributes the contacts it resolves directly, such as a foot on rigid ground.
    The other solver contributes the coupling force, such as the push of MPM sand on the foot.
    :attr:`MultiSolverContactSensorData.solver_forces_w` reports both in :attr:`solver_names` order.
    The source contribution is zero for a solver that does not report contact forces.

    Their sum drives the usual net force, history and air and contact times. Coupling reports a single
    wrench per body, so the sum counts as normal force. Friction tracking, contact points, filter
    objects and shape-level sensing are unsupported.
    """

    cfg: MultiSolverContactSensorCfg

    def __init__(self, cfg: MultiSolverContactSensorCfg, sim):
        super().__init__(cfg, sim)
        self._data: MultiSolverContactSensorData = MultiSolverContactSensorData()
        self._solver_names: list[str] = []

    @property
    def solver_names(self) -> list[str]:
        """Ordered names of the solvers: the entry names of the coupled solver."""
        return self._solver_names

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        super().reset(env_ids, env_mask)
        wp.launch(
            make_masked_fill(wp.vec3f, 3),
            dim=self._data._solver_forces_w.shape,
            inputs=[wp.vec3f(0.0), self._resolve_indices_and_mask(env_ids, env_mask), None],
            outputs=[self._data._solver_forces_w],
            device=self._device,
        )

    def _create_contact_view(self) -> SensorContact:
        """Use the full model's body ordering for the combined force and debug arrows."""
        solver_cfg = self._backend_manager.backend.cfg.solver_cfg
        if not isinstance(solver_cfg, CouplerCfg):
            raise RuntimeError("MultiSolverContactSensor requires a coupled solver (CouplerCfg).")
        if len(solver_cfg.entries) != 2:
            raise RuntimeError("MultiSolverContactSensor requires a coupled solver with two entries.")
        if isinstance(solver_cfg, CouplerAdmmCfg) and not hasattr(SolverCoupledADMM, "get_coupling_body_wrenches"):
            raise RuntimeError("ADMM contact sensing requires Newton with SolverCoupled.get_coupling_body_wrenches.")
        if self.cfg.track_friction_forces:
            raise RuntimeError("Coupling forces cannot be split into normal and friction forces.")
        if self.cfg.sensor_shape_prim_expr or self._generate_force_matrix:
            raise RuntimeError("MultiSolverContactSensor senses whole bodies and does not support filter objects.")
        self._solver_names = [entry.name for entry in solver_cfg.entries]
        self._body_pattern = re.compile(self.cfg.prim_path)
        view = SensorContact(self._backend_manager.backend.model, sensing_bodies=self._body_pattern)
        self._sensor_bodies = wp.array(view.sensing_indices, dtype=wp.int32, device=self._device)
        self._solver_forces = wp.zeros((len(view.sensing_indices), 2), dtype=wp.vec3f, device=self._device)
        self._backend_manager.register_solver_init_callback(self._find_solvers, owner=self)
        return view

    def _create_buffers(self) -> None:
        super()._create_buffers()
        self._data._solver_forces_w = wp.zeros(
            (self._num_envs, self._num_sensors, 2), dtype=wp.vec3f, device=self._device
        )
        self._data._solver_forces_w_ta = None

    def _find_solvers(self) -> None:
        """Look up which solver moves each sensed body and ask those solvers to report their contact forces.

        Runs once, when the coupled solver has been built.
        """
        backend = self._backend_manager.backend
        coupler = backend.solver_ops
        bodies = self.contact_view.sensing_indices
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

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        self._solver_forces.zero_()
        for body_wrenches in coupling_body_wrenches(self._backend_manager.backend.solver):
            wp.launch(
                make_add_coupling_forces(),
                dim=self._sensor_bodies.shape[0],
                inputs=[env_mask, self._num_sensors, self._sensor_bodies, self._sensor_source, body_wrenches],
                outputs=[self._solver_forces],
                device=self._device,
            )
        for source in self._source_contacts:
            # the entry's step records the contacts that its forces belong to
            source.sensor.update(None, source.observables.contacts, observables=source.observables)
            wp.launch(
                make_source_contact_forces(),
                dim=source.row_sensors.shape[0],
                inputs=[
                    env_mask,
                    self._num_sensors,
                    source.row_sensors,
                    self._sensor_source,
                    source.solver_index,
                    source.sensor.total_force,
                ],
                outputs=[self._solver_forces],
                device=self._device,
            )
        wp.launch(
            make_update_solver_forces(),
            dim=(self._num_envs, self._num_sensors),
            inputs=[env_mask, self._sensor_bodies, self._backend_manager.backend.state_0.body_q, self._solver_forces],
            outputs=[self.contact_view.sensing_transforms, self._newton_total_force_view, self._data._solver_forces_w],
            device=self._device,
        )
        super()._update_buffers_impl(env_mask)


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


@cache
def make_source_contact_forces() -> wp.Kernel:
    """Scatter each entry's body forces into the rows it owns, skipping any proxy bodies."""

    @wp.kernel(module="unique")
    def source_contact_forces(
        env_mask: wp.array(dtype=wp.bool),
        sensors_per_env: int,
        row_sensors: wp.array(dtype=wp.int32),
        sensor_source: wp.array(dtype=wp.int32),
        solver: int,
        contact_force: wp.array(dtype=wp.vec3),
        solver_forces: wp.array2d(dtype=wp.vec3f),
    ):
        row = wp.tid()
        sensor = row_sensors[row]
        if env_mask[sensor // sensors_per_env] and sensor_source[sensor] == solver:
            solver_forces[sensor, solver] = contact_force[row]

    return source_contact_forces


@cache
def make_add_coupling_forces() -> wp.Kernel:
    """Accumulate the other entry's force across all proxy directions."""

    @wp.kernel(module="unique")
    def add_coupling_forces(
        env_mask: wp.array(dtype=wp.bool),
        sensors_per_env: int,
        sensor_bodies: wp.array(dtype=wp.int32),
        sensor_source: wp.array(dtype=wp.int32),
        body_wrenches: wp.array(dtype=wp.spatial_vector),
        solver_forces: wp.array2d(dtype=wp.vec3f),
    ):
        sensor = wp.tid()
        if env_mask[sensor // sensors_per_env] and sensor_source[sensor] >= 0:
            other = 1 - sensor_source[sensor]
            solver_forces[sensor, other] = solver_forces[sensor, other] + wp.spatial_top(
                body_wrenches[sensor_bodies[sensor]]
            )

    return add_coupling_forces


@cache
def make_update_solver_forces() -> wp.Kernel:
    """Publish the two force columns, their sum and the body poses used for debug arrows."""

    @wp.kernel(module="unique")
    def update_solver_forces(
        env_mask: wp.array(dtype=wp.bool),
        sensor_bodies: wp.array(dtype=wp.int32),
        body_q: wp.array(dtype=wp.transform),
        solver_forces: wp.array2d(dtype=wp.vec3f),
        sensing_transforms: wp.array(dtype=wp.transform),
        total_force: wp.array(dtype=wp.vec3f),
        solver_forces_w: wp.array3d(dtype=wp.vec3f),
    ):
        env, sensor = wp.tid()
        if not env_mask[env]:
            return
        row = env * solver_forces_w.shape[1] + sensor
        sensing_transforms[row] = body_q[sensor_bodies[row]]
        total = wp.vec3f(0.0)
        for solver in range(solver_forces.shape[1]):
            total += solver_forces[row, solver]
            solver_forces_w[env, sensor, solver] = solver_forces[row, solver]
        total_force[row] = total

    return update_solver_forces
