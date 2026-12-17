# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

from .place_toy2box_env_cfg import AgibotPlaceToy2BoxEnvCfg


class IKRelAgibotPlaceToy2BoxEnvCfg(AgibotPlaceToy2BoxEnvCfg):
    """Place the toy truck in the box with right-arm relative differential IK."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # Relative IK reuses the measured pose, so gravity would accumulate drift at rest.
        self.scene.robot.spawn.rigid_props.disable_gravity = True
        self.scene.robot.soft_joint_pos_limit_factor = 0.99
        # Use uniform reach gains, reducing joint 1 stiffness from 1e7 and damping all seven arm joints.
        self.scene.robot.actuators["right_arm"].stiffness = 20000.0
        self.scene.robot.actuators["right_arm"].damping = 300.0
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["right_arm_joint.*"],
            body_name="right_gripper_center",
            clip={"pos_.*": (-0.018, 0.018)},
            clip_to_soft_joint_limits=True,
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="adaptive_dls",
                # Favor the grasp point when matching the wrist orientation would fully extend the elbow.
                orientation_weight=0.2,
                joint_limit_avoidance_gain=0.12,
            ),
        )
