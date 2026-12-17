# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Use the same actor, asymmetric critic and PPO schedule as the original pouring policy."""

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.franka_pour.config.franka.agents.rsl_rl_ppo_cfg import FrankaPourResetDatasetPPORunnerCfg


@configclass
class FrankaPourPPORunnerCfg(FrankaPourResetDatasetPPORunnerCfg):
    experiment_name = "franka_pour_mdp2"
