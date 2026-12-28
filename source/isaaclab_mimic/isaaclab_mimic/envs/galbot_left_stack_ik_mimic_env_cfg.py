# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.stack.config.galbot.stack_ik_rel_env_cfg import IKRelGalbotLeftArmCubeStackEnvCfg


@configclass
class IKGalbotLeftArmGripperCubeStackRelMimicEnvCfg(IKRelGalbotLeftArmCubeStackEnvCfg, MimicEnvCfg):
    """Generate left-arm Galbot cube stacks using relative differential IK."""

    class_type: type | str = "{DIR}.galbot_stack_ik_rel_mimic_env:IKGalbotCubeStackRelMimicEnv"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.translation_limit = self.actions.arm_action.clip["pos_.*"][1]
        # Integrate finger contacts at a smaller timestep without changing the control period.
        self.decimation *= 2
        self.sim.dt /= 2
        self.sim.render_interval *= 2
        self.actions.arm_action.controller = replace(
            self.actions.arm_action.controller,
            ik_method="adaptive_dls",
            ik_params=None,
            orientation_weight=0.08,
            joint_limit_avoidance_gain=0.06,
        )

        # Allow time for interpolation at each of the four subtask boundaries.
        self.episode_length_s = 40.0
        self.datagen_config.name = "demo_src_stack_isaac_lab_task_D0"
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_select_src_per_subtask = True

        self.subtask_configs["galbot"] = [
            SubTaskConfig(
                object_ref=cube,
                subtask_term_signal=signal,
                subtask_term_offset_range=end,
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 2},
                action_noise=0.001,
                num_interpolation_steps=20,
            )
            for cube, signal, end in (
                ("cube_2", "grasp_1", (18, 25)),
                # Complete the retreat above the stack before switching to the third cube.
                ("cube_1", "stack_1", (30, 35)),
                # Lift the third cube clear of the stack before transferring it.
                ("cube_3", "grasp_2", (45, 50)),
                ("cube_2", None, (0, 0)),
            )
        ]


@configclass
class IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg(IKGalbotLeftArmGripperCubeStackRelMimicEnvCfg):
    """Generate absolute wrist targets for the same four grasp and stack subtasks."""

    class_type: type | str = "{DIR}.galbot_stack_ik_abs_mimic_env:IKGalbotCubeStackAbsMimicEnv"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.arm_action.controller = replace(self.actions.arm_action.controller, use_relative_mode=False)
        self.actions.arm_action.clip = None
        # Keyboard and SpaceMouse provide relative poses. Generate absolute poses from those recordings.
        self.teleop_devices = None
        self.recording_task = "Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel-Mimic-v0"
