# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.place.config.agibot.place_upright_mug_ik_rel_env_cfg import (
    IKRelAgibotPlaceUprightMugEnvCfg,
)


@configclass
class IKAgibotPlaceUprightMugMimicEnvCfg(IKRelAgibotPlaceUprightMugEnvCfg, MimicEnvCfg):
    """Generate upright mug placements with the left arm and relative differential IK."""

    class_type: type | str = "{DIR}.pick_place_mimic_env:PickPlaceRelMimicEnv"

    def __post_init__(self) -> None:
        super().__post_init__()
        # Resolve gripper contacts with smaller physics steps without changing demonstration timing.
        self.decimation *= 2
        self.sim.dt /= 2
        self.sim.render_interval *= 2
        # Maintain pad contact while the wrist turns the mug upright.
        self.actions.gripper_action.close_command_expr = {"left_hand_joint1": 0.50, "left_.*_Support_Joint": 0.50}
        # Favor grasp position near the arm reach limit while tracking wrist rotation.
        self.actions.arm_action.controller = replace(
            self.actions.arm_action.controller,
            orientation_weight=0.30,
            joint_limit_avoidance_gain=0.10,
        )

        # Allow replaying full Mimic trajectories (source + 2 subtask interpolations can exceed 10 s).
        self.episode_length_s = 15.0
        self.datagen_config.name = "demo_src_place_upright_mug_task_D0"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_num_trials = 10
        self.datagen_config.generation_select_src_per_subtask = False
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True

        self.subtask_configs["agibot"] = [
            SubTaskConfig(
                object_ref="mug",
                subtask_term_signal="grasp",
                # Keep the lift and start of the wrist turn in the mug frame before switching to placement.
                subtask_term_offset_range=(45, 55),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.001,
                num_interpolation_steps=15,
            ),
            SubTaskConfig(
                object_ref=None,
                subtask_term_signal=None,
                action_noise=0.001,
                # Give the wrist time to turn the lifted mug upright before release.
                num_interpolation_steps=30,
            ),
        ]
