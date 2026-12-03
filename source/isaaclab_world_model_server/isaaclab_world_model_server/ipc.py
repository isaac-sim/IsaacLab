# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility imports; use :mod:`isaaclab_world_model_transport.ipc`."""

from isaaclab_world_model_transport.ipc import (
    SharedBuffer as SharedBuffer,
)
from isaaclab_world_model_transport.ipc import (
    SharedEvent as SharedEvent,
)
from isaaclab_world_model_transport.ipc import (
    available as available,
)
from isaaclab_world_model_transport.ipc import (
    can_access_peer as can_access_peer,
)
from isaaclab_world_model_transport.ipc import (
    device_by_uuid as device_by_uuid,
)
from isaaclab_world_model_transport.ipc import (
    gpu_uuid as gpu_uuid,
)
from isaaclab_world_model_transport.ipc import (
    visible_gpus as visible_gpus,
)
