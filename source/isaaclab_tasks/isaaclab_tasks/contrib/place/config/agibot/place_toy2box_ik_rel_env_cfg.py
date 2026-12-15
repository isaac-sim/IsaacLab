# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import replace

from .place_toy2box_rmp_rel_env_cfg import AgibotPlaceToy2BoxEnvCfg


class IKRelAgibotPlaceToy2BoxEnvCfg(AgibotPlaceToy2BoxEnvCfg):
    """Place the toy truck in the box with right-arm relative differential IK."""

    def __post_init__(self) -> None:
        super().__post_init__()

        # Dampen the reaching arm without changing the finger drives or the other tasks.
        actuators = self.scene.robot.actuators
        self.scene.robot = replace(
            self.scene.robot,
            soft_joint_pos_limit_factor=0.99,
            actuators={
                **actuators,
                "right_arm": replace(actuators["right_arm"], stiffness=20000.0, damping=300.0),
            },
        )
        self.use_relative_mode = True
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["right_arm_joint.*"],
            body_name="right_gripper_center",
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
