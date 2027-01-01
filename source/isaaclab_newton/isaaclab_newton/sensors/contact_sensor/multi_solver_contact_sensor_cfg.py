# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from .contact_sensor_cfg import ContactSensorCfg

if TYPE_CHECKING:
    from .multi_solver_contact_sensor import MultiSolverContactSensor


@configclass
class MultiSolverContactSensorCfg(ContactSensorCfg):
    """Configuration of a contact sensor for bodies under a coupled solver.

    See :class:`~isaaclab_newton.sensors.MultiSolverContactSensor`.
    """

    class_type: type["MultiSolverContactSensor"] | str = "{DIR}.multi_solver_contact_sensor:MultiSolverContactSensor"
