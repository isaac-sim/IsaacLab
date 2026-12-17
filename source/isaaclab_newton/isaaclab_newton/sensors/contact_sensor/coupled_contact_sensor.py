# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass, field

import warp as wp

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
    """A contact sensor for the force that the other solvers of a coupled solver put on bodies.

    A coupled solver (:class:`~isaaclab_newton.physics.coupling.CouplerCfg`) lets several solvers act on
    each other: bodies of one solver touch the material of another, such as sand or snow of an MPM solver,
    or cloth, cables and soft bodies of a VBD solver. That force does not pass through the rigid contacts
    of one solver, and Newton's coupled solvers do not report contact forces, so :class:`ContactSensor`
    cannot be used with them.

    This sensor reports that force for each of its bodies: the proxy feedback of a proxy coupler, or the
    contacts between entries of an ADMM coupler. The net force, its history and the air and contact times
    follow from it, so terms written for a contact sensor work on a coupled solver without change.

    The coupled solver reports one force for each body. The force therefore counts as normal force, has no
    contact point, and cannot be split by filter object. Contacts that one solver resolves among its own
    bodies and shapes are not part of it.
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
        return _CouplingForceView(
            sensing_indices=bodies,
            total_force=wp.zeros(len(bodies), dtype=wp.vec3f, device=self._device),
            total_force_friction=wp.zeros(len(bodies), dtype=wp.vec3f, device=self._device),
        )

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
        super()._update_buffers_impl(env_mask)
