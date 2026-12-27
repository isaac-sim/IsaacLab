# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL SuperMimic configuration of the G1 task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl.supermimic_cfg import RslRlSuperMimicTaskCfg

from isaaclab_tasks.core.motion_tracking.config.g1.agents.rsl_rl_supermimic_cfg import G1MotionSuperMimicRunnerCfg


@configclass
class SuperMimicTaskCfg(RslRlSuperMimicTaskCfg):
    class_name = "isaaclab_tasks_experimental.mdp2.supermimic.differentiable_task:MotionTrackingTask"

    def configure_env(self, env_cfg, runner_cfg, *, inference: bool = False):
        num_envs, wm = env_cfg.scene.num_envs, runner_cfg.algorithm.world_model_cfg
        wm.replay_buffer_capacity = 1000 * num_envs
        runner_cfg.algorithm.updates_per_step = (
            num_envs * runner_cfg.replay_ratio / (wm.num_updates * wm.batch_size * (wm.window_length + 1))
        )


@configclass
class G1SuperMimicRunnerCfg(G1MotionSuperMimicRunnerCfg):
    experiment_name = "g1_supermimic"
    max_iterations = 10000
    # The task's policy group already leaves the reference command to the actor_goal group
    separate_goal_terms = ()

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.task_cfg = SuperMimicTaskCfg()
