# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warp as wp

from isaaclab.utils.warp import ProxyArray

from .contact_sensor_data import ContactSensorData


class MultiSolverContactSensorData(ContactSensorData):
    """Data container for the multi-solver contact sensor."""

    _solver_forces_w: wp.array | None = None
    _solver_forces_w_ta: ProxyArray | None = None

    @property
    def solver_forces_w(self) -> ProxyArray | None:
        """The force [N] that each solver puts on the sensors, in world frame.

        `wp.vec3f` array whose shape is (N, S, K) where N is the number of environments, S is the number of
        sensors and K is the number of solvers, in the order of
        :attr:`~isaaclab_newton.sensors.MultiSolverContactSensor.solver_names`. Note, that when casted to as a
        `torch.Tensor`, the shape will be (N, S, K, 3).

        Its sum over the solvers is :attr:`net_forces_w`.
        """
        if self._solver_forces_w is None:
            return None
        if self._solver_forces_w_ta is None:
            self._solver_forces_w_ta = ProxyArray(self._solver_forces_w)
        return self._solver_forces_w_ta
