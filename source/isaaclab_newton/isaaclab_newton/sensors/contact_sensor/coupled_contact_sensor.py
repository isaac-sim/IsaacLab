# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco_warp as mjw
import numpy as np
import warp as wp

from isaaclab_newton.physics import MJWarpSolver
from isaaclab_newton.physics.coupling import CouplerCfg, coupling_body_wrenches
from isaaclab_newton.physics.newton_backend import _compile_label_pattern

from .contact_sensor import ContactSensor
from .coupled_contact_sensor_cfg import CoupledContactSensorCfg


@wp.kernel
def _add_body_forces(
    sensor_bodies: wp.array(dtype=wp.int32),
    body_wrenches: wp.array(dtype=wp.spatial_vector),
    total_force: wp.array(dtype=wp.vec3f),
):
    """Add the force on each sensor's body to the sensor's total force."""
    sensor = wp.tid()
    total_force[sensor] += wp.spatial_top(body_wrenches[sensor_bodies[sensor]])


@wp.kernel
def _add_mjwarp_contact_forces(
    contact_count: wp.array(dtype=wp.int32),
    contact_world: wp.array(dtype=wp.int32),
    contact_geom: wp.array(dtype=wp.vec2i),
    geom_to_shape: wp.array2d(dtype=wp.int32),
    shape_body: wp.array(dtype=wp.int32),
    body_sensor: wp.array(dtype=wp.int32),
    contact_wrenches: wp.array(dtype=wp.spatial_vector),
    total_force: wp.array(dtype=wp.vec3f),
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
            wp.atomic_add(total_force, sensor, float(2 * side - 1) * force)


@dataclass
class _MJWarpContacts:
    """An MJWarp solver of the coupled solver, with the buffers to read its contact forces."""

    solver: object
    contact_ids: wp.array
    contact_wrenches: wp.array


@dataclass
class _CouplingForceView:
    """The part of Newton's contact sensor that :class:`ContactSensor` reads, filled from coupling wrenches."""

    sensing_indices: list[int]
    total_force: wp.array
    total_force_friction: wp.array
    sensing_type: str = "body"
    counterpart_type: str | None = None
    counterpart_indices: list[list[int]] = field(default_factory=list)
    force_matrix: wp.array | None = None


class CoupledContactSensor(ContactSensor):
    """A contact sensor for bodies under a coupled solver.

    A coupled solver (:class:`~isaaclab_newton.physics.coupling.CouplerCfg`) lets several solvers act on
    each other: bodies of one solver touch the material of another, such as sand or snow of an MPM solver,
    or cloth, cables and soft bodies of a VBD solver. Newton's coupled solvers do not report contact forces,
    so :class:`ContactSensor` cannot be used with them.

    This sensor reports, for each of its bodies, the sum of two forces:

    * the force of the other solvers: the proxy feedback of a proxy coupler, or the contacts between entries
      of an ADMM coupler;
    * the force of the rigid contacts that an MJWarp entry resolves, such as a foot on rigid ground.

    The net force, its history and the air and contact times follow from that sum, so terms written for a
    contact sensor work on a coupled solver without change, also where some environments hold a material
    and others only rigid ground.

    The sensor reports one force for each body. The force therefore counts as normal force, has no contact
    point, and cannot be split by filter object. Contacts that an entry other than MJWarp resolves among its
    own bodies and shapes are not part of it.
    """

    cfg: CoupledContactSensorCfg
    """The configuration parameters."""

    def _create_contact_view(self) -> _CouplingForceView:
        if not isinstance(self._backend_manager.backend.cfg.solver_cfg, CouplerCfg):
            raise RuntimeError("CoupledContactSensor requires a coupled solver (CouplerCfg).")
        if self.cfg.sensor_shape_prim_expr or self._generate_force_matrix:
            raise RuntimeError("CoupledContactSensor senses whole bodies and does not support filter objects.")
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
        # the solvers are built after the sensors, so their contact buffers are looked up on the first update
        self._mjwarp_contacts: list[_MJWarpContacts] | None = None
        return _CouplingForceView(
            sensing_indices=bodies,
            total_force=wp.zeros(len(bodies), dtype=wp.vec3f, device=self._device),
            total_force_friction=wp.zeros(len(bodies), dtype=wp.vec3f, device=self._device),
        )

    def _find_mjwarp_contacts(self) -> list[_MJWarpContacts]:
        """Return the MJWarp solvers of the coupled solver, each with buffers sized for its contacts."""
        mjwarp_contacts = []
        for entry in self._backend_manager.backend.solver_ops.entries.values():
            if isinstance(entry, MJWarpSolver) and not entry.cfg.use_mujoco_cpu:
                capacity = entry.native.mjw_data.contact.geom.shape[0]
                mjwarp_contacts.append(
                    _MJWarpContacts(
                        solver=entry.native,
                        contact_ids=wp.array(np.arange(capacity, dtype=np.int32), device=self._device),
                        contact_wrenches=wp.zeros(capacity, dtype=wp.spatial_vector, device=self._device),
                    )
                )
        return mjwarp_contacts

    def _update_buffers_impl(self, env_mask: wp.array):
        self._newton_total_force_view.zero_()
        for body_wrenches in coupling_body_wrenches(self._backend_manager.backend.solver):
            wp.launch(
                _add_body_forces,
                dim=self._sensor_bodies.shape[0],
                inputs=[self._sensor_bodies, body_wrenches],
                outputs=[self._newton_total_force_view],
                device=self._device,
            )
        if self._mjwarp_contacts is None:
            self._mjwarp_contacts = self._find_mjwarp_contacts()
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
                ],
                outputs=[self._newton_total_force_view],
                device=self._device,
            )
        super()._update_buffers_impl(env_mask)
