# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVPhysX views with the PhysX tensor-API surface the visuo-tactile sensor uses.

The sensor reads body poses, centers of mass and velocities through ``create_rigid_body_view`` and queries
the contact object's signed distance field through ``create_sdf_shape_view``. OVPhysX has no simulation
view object, so :class:`OvPhysxTactileSimView` provides those two factories on top of
:class:`~isaaclab_ov.sim.views.OvPhysxView` and :meth:`ovphysx.PhysX.evaluate_sdf_shapes`, with the same
array layouts: poses and centers of mass as ``wp.transformf`` ``[x, y, z, qx, qy, qz, qw]``, velocities as
``wp.spatial_vectorf`` ``[linear, angular]`` and SDF samples as ``(N, Q, 4)`` ``[grad_x, grad_y, grad_z, distance]``.
"""

from __future__ import annotations

from typing import Any

import warp as wp


class _OvPhysxRigidBodyView:
    """Pose, center of mass and velocity reads for rigid bodies or articulation links."""

    def __init__(self, physx: Any, pattern: str, device: str):
        from isaaclab_ov.sim.views import OvPhysxView

        self._view = OvPhysxView(physx, pattern, device)
        # Per-step reads fill these buffers, allocated on the first read.
        self._poses: wp.array | None = None
        self._velocities: wp.array | None = None

    def get_transforms(self) -> wp.array:
        self._poses = self._view.get_attribute("rigid_body_pose", out=self._poses)
        return self._poses

    def get_coms(self) -> wp.array:
        # A body property: OVPhysX serves it from host memory, and the sensor moves it to its device.
        return self._view.get_attribute("rigid_body_com_pose")

    def get_velocities(self) -> wp.array:
        self._velocities = self._view.get_attribute("rigid_body_velocity", out=self._velocities)
        return self._velocities


class _OvPhysxSdfShapeView:
    """Signed distance and gradient queries on the SDF collision shapes matching a pattern."""

    def __init__(self, physx: Any, pattern: str):
        self._physx = physx
        self._pattern = pattern
        self._out: wp.array | None = None

    def get_sdf_and_gradients(self, points: wp.array) -> wp.array:
        """Evaluate the SDF at ``points`` of shape ``(N, Q, 3)`` given in each shape's mesh frame."""
        shape = (points.shape[0], points.shape[1], 4)
        if self._out is None or self._out.shape != shape:
            self._out = wp.zeros(shape, dtype=wp.float32, device=points.device)
        self._physx.evaluate_sdf_shapes(points, self._out, pattern=self._pattern)
        return self._out


class OvPhysxTactileSimView:
    """Factory for the rigid-body and SDF views the visuo-tactile sensor needs, backed by OVPhysX."""

    def __init__(self, physx: Any, device: str):
        self._physx = physx
        self._device = device

    def create_rigid_body_view(self, patterns: list[str]) -> _OvPhysxRigidBodyView:
        if len(patterns) != 1:
            raise ValueError(f"Expected one body pattern, got {patterns}.")
        return _OvPhysxRigidBodyView(self._physx, patterns[0], self._device)

    def create_sdf_shape_view(self, pattern: str, max_query_points: int) -> _OvPhysxSdfShapeView:
        # The number of query points is read from the arrays on every call.
        del max_query_points
        return _OvPhysxSdfShapeView(self._physx, pattern)
