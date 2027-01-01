# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.utils import preset

from .env_cfg.scene_cfg import BED_SIZE
from .rough_env_cfg import G1MPMRoughEnvCfg


@configclass
class G1MPMFlatEnvCfg(G1MPMRoughEnvCfg):
    """Velocity tracking of a Unitree G1 with box feet on flat ground covered with sand.

    By default the sand is a pool that follows the robot (``streaming``); select ``presets=full`` for a sand bed
    in every environment that is simulated as a whole.
    """

    def __post_init__(self):
        super().__post_init__()

        # scene
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.env_spacing = preset(default=4.0, full=BED_SIZE[0] + 2.0)
        # curriculum
        self.curriculum.terrain_levels = None
