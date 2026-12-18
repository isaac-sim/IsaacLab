# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build the Newton pouring scene before MDP2 binds its terms."""

from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_newton.cloner import newton_builder_world_hook

from .config.franka.franka_env_cfg import FrankaPourEnvCfg
from .world import PourWorldBuilder


class FrankaPourEnv(MDP2RLEnv):
    """Franka pouring with proxy-coupled cups and granular media."""

    cfg: FrankaPourEnvCfg

    def _init_sim(self) -> None:
        with newton_builder_world_hook(PourWorldBuilder(self.cfg)):
            super()._init_sim()
