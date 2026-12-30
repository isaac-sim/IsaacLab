# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from ...utils.backend_utils import FactoryBase
from .base_rigid_object import BaseRigidObject
from .base_rigid_object_data import BaseRigidObjectData


class RigidObject(FactoryBase, BaseRigidObject):
    """Factory for creating rigid object instances."""

    data: BaseRigidObjectData

    def __new__(cls, *args, **kwargs) -> BaseRigidObject:
        """Create a new instance of a rigid object based on the backend."""
        # The `FactoryBase` __new__ method will handle the logic and return
        # an instance of the correct backend-specific rigid object class,
        # which is guaranteed to be a subclass of `BaseRigidObject` by convention.
        return super().__new__(cls, *args, **kwargs)
