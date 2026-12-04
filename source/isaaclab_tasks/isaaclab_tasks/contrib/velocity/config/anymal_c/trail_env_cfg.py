# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass, replace

from isaaclab_contrib.terrains.config import TRAIL_TERRAINS_CFG

from .rough_env_cfg import AnymalCRoughEnvCfg


@configclass
class AnymalCTrailEnvCfg(AnymalCRoughEnvCfg):
    """ANYmal-C velocity tracking on mountain-bike trails, rendered with their semantic vertex colors."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain = replace(self.scene.terrain, terrain_generator=TRAIL_TERRAINS_CFG, visual_material=None)
