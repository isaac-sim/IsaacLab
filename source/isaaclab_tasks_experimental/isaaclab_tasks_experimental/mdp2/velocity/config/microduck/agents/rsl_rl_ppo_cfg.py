# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keep the source task's PPO recipe and use a separate training log directory."""

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg as BaseRunnerCfg


@configclass
class MicroDuckPPORunnerCfg(BaseRunnerCfg):
    experiment_name = "microduck_mdp2"
    max_iterations = 50000
    save_interval = 250
