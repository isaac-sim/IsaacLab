# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Transport-independent world-model interfaces and tensor layouts."""

from .spec import TensorSpec as TensorSpec
from .world_model import (
    WorldModel as WorldModel,
    WorldModelAttribute as WorldModelAttribute,
    WorldModelSpec as WorldModelSpec,
)
