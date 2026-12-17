# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from .contact_sensor_cfg import ContactSensorCfg

if TYPE_CHECKING:
    from .coupled_contact_sensor import CoupledContactSensor


@configclass
class CoupledContactSensorCfg(ContactSensorCfg):
    """Configuration of a contact sensor for the force that the other solvers of a coupled solver put on bodies.

    See :class:`~isaaclab_newton.sensors.CoupledContactSensor`.
    """

    class_type: type["CoupledContactSensor"] | str = "{DIR}.coupled_contact_sensor:CoupledContactSensor"
