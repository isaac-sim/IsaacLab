# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""XR anchor configuration (legacy).

.. deprecated::
    Use :class:`~isaaclab_teleop.XrCfg` and :func:`~isaaclab_teleop.remove_camera_configs` from
    :mod:`isaaclab_teleop`. The OpenXR devices and retargeters were removed with Kit XR; use
    :class:`~isaaclab_teleop.IsaacTeleopDevice` instead.
"""

from ...utils.module import lazy_export

lazy_export()
