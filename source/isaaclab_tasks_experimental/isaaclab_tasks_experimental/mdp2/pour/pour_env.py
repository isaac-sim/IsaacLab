# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build the shared Newton pouring scene before MDP2 binds its terms."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_newton.cloner import newton_builder_world_hook

from isaaclab_tasks.contrib.franka_pour.pour_env import PourWorldBuilder
from isaaclab_tasks.contrib.franka_pour.pour_env_cfg import configure_mpm_capacities, pour_reset_contract

from .config.franka.franka_env_cfg import FrankaPourEnvCfg, FrankaPourTaskCfg


class FrankaPourEnv(MDP2RLEnv):
    """Franka pouring with proxy-coupled cups and granular media."""

    cfg: FrankaPourEnvCfg

    def _init_sim(self) -> None:
        configure_mpm_capacities(self.cfg)
        with newton_builder_world_hook(PourWorldBuilder(self.cfg)):
            super()._init_sim()

    def _build(self, task: mdp2.TaskCfg, previous: tuple[mdp2.MDP, mdp2.MDPState] | None = None) -> None:
        # Apply the final overrides both at startup and when update_task replaces the task on this scene.
        if isinstance(task, FrankaPourTaskCfg):
            if not 0.0 < task.commands.target.params["fraction"] <= 1.0:
                raise ValueError("The target fraction must lie in (0, 1].")
            remaining = task.observations.policy.time_remaining
            if remaining is not None:
                remaining.params["episode_length_s"] = task.terminations.time_out.episode_length_s
            task.events.reset.params["source"].contract = pour_reset_contract(
                self.cfg,
                task.actions.gripper_action.params["close_position"],
                task.quantities.learning.params["contact_min_deflection"],
            )
        super()._build(task, previous)
