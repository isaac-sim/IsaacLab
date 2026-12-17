# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.stack.config.galbot.stack_right_arm_suction_ik_rel_env_cfg import (
    IKRelGalbotRightArmSuctionCubeStackEnvCfg,
)


@configclass
class IKGalbotRightArmSuctionCubeStackRelMimicEnvCfg(IKRelGalbotRightArmSuctionCubeStackEnvCfg, MimicEnvCfg):
    """Generate right-arm cube stacks using relative IK and suction."""

    class_type: type | str = "{DIR}.galbot_stack_ik_rel_mimic_env:IKGalbotCubeStackRelMimicEnv"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.translation_limit = self.actions.arm_action.clip["pos_.*"][1]
        # Allow replaying full Mimic trajectories (source + 4 subtask interpolations can exceed 30 s).
        self.episode_length_s = 40.0
        self.datagen_config.name = "demo_src_stack_isaac_lab_task_D0"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_num_trials = 10
        self.datagen_config.generation_select_src_per_subtask = True
        self.datagen_config.generation_select_src_per_arm = True
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True

        # Approach each cube from a nearby demonstration and switch frames after lift or release.
        self.subtask_configs["galbot"] = [
            SubTaskConfig(
                object_ref=cube,
                subtask_term_signal=signal,
                first_subtask_start_offset_range=start,
                subtask_term_offset_range=end,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.001,
                num_interpolation_steps=25,
            )
            for cube, signal, start, end in (
                ("cube_2", "grasp_1", (15, 15), (25, 30)),
                ("cube_1", "stack_1", (0, 0), (22, 28)),
                ("cube_3", "grasp_2", (0, 0), (28, 33)),
                ("cube_2", None, (0, 0), (0, 0)),
            )
        ]


@configclass
class IKGalbotRightArmSuctionCubeStackAbsMimicEnvCfg(IKGalbotRightArmSuctionCubeStackRelMimicEnvCfg):
    """Use absolute pose targets with the same suction and subtask settings."""

    class_type: type | str = "{DIR}.galbot_stack_ik_abs_mimic_env:IKGalbotCubeStackAbsMimicEnv"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.arm_action.controller = replace(self.actions.arm_action.controller, use_relative_mode=False)
        # Limits on incremental motions do not apply to absolute poses.
        self.actions.arm_action.clip = None
        # Record and annotate relative demonstrations. Absolute targets are generated from them.
        self.teleop_devices = None
        self.recording_task = "IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel-Mimic"
