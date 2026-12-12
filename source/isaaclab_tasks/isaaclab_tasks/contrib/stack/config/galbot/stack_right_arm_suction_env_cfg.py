# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Galbot right-arm suction stack tasks, which run on Newton, the only surface-gripper backend."""

import os

from isaaclab.assets import SurfaceGripperCfg
from isaaclab.controllers.config.rmp_flow import GALBOT_RIGHT_ARM_RMPFLOW_CFG
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.envs.mdp.actions.actions_cfg import SurfaceGripperBinaryActionCfg
from isaaclab.envs.mdp.actions.rmpflow_actions_cfg import RMPFlowActionCfg
from isaaclab.utils import configclass

from isaaclab_tasks.contrib import ISAACLAB_TELEOP_AVAILABLE
from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.stack_env_cfg import PhysicsCfg
from isaaclab_tasks.utils import preset

from .stack_joint_pos_env_cfg import GalbotLeftArmCubeStackEnvCfg, _build_se3_abs_gripper_pipeline


@configclass
class GalbotRightArmCubeStackEnvCfg(GalbotLeftArmCubeStackEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        physics = PhysicsCfg().newton_mjwarp
        self.sim.physics = preset(default=physics, newton_mjwarp=physics)

        # Move to area below right hand (invert y-axis)
        left, right = self.events.randomize_cube_positions.params["pose_range"]["y"]
        self.events.randomize_cube_positions.params["pose_range"]["y"] = (-right, -left)

        # Set actions for the specific robot type (galbot)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["right_arm_joint.*"], scale=0.5, use_default_offset=True
        )

        self.scene.surface_gripper = SurfaceGripperCfg(prim_path="{ENV_REGEX_NS}/Robot/right_suction_cup_tcp_link")

        # Set surface gripper action
        self.actions.gripper_action = SurfaceGripperBinaryActionCfg(
            asset_name="surface_gripper",
            open_command=-1.0,
            close_command=1.0,
        )

        self.scene.ee_frame.target_frames[0].prim_path = "{ENV_REGEX_NS}/Robot/right_suction_cup_tcp_link"

        # Isaac Capture-based teleoperation pipeline (right hand)
        if ISAACLAB_TELEOP_AVAILABLE:
            from isaaclab_teleop import IsaacTeleopCfg

            self.isaac_teleop = IsaacTeleopCfg(
                pipeline_builder=lambda: _build_se3_abs_gripper_pipeline(hand_side="right"),
                sim_device=self.sim.device,
                **({"xr_cfg": self.xr} if self.xr is not None else {}),
            )


##
# RmpFlow Controller for Galbot Right Arm Cube Stack Task (with Surface Gripper)
##
@configclass
class RmpFlowGalbotRightArmCubeStackEnvCfg(GalbotRightArmCubeStackEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # read use_relative_mode from environment variable
        # True for record_demos, and False for replay_demos, annotate_demos and generate_demos
        use_relative_mode_env = os.getenv("USE_RELATIVE_MODE", "True")
        self.use_relative_mode = use_relative_mode_env.lower() in ["true", "1", "t"]

        # Set actions for the specific robot type (Galbot)
        self.actions.arm_action = RMPFlowActionCfg(
            asset_name="robot",
            joint_names=["right_arm_joint.*"],
            body_name="right_suction_cup_tcp_link",
            controller=GALBOT_RIGHT_ARM_RMPFLOW_CFG,
            scale=1.0,
            use_relative_mode=self.use_relative_mode,
        )

        # Relative mode uses legacy teleop (keyboard/spacemouse) instead of XR;
        # absolute mode keeps the inherited XR isaac_teleop pipeline.
        if self.use_relative_mode:
            self.isaac_teleop = None
            self.teleop_devices = DevicesCfg(
                devices={
                    "keyboard": Se3KeyboardCfg(
                        pos_sensitivity=0.05,
                        rot_sensitivity=0.05,
                    ),
                    "spacemouse": Se3SpaceMouseCfg(
                        pos_sensitivity=0.05,
                        rot_sensitivity=0.05,
                    ),
                }
            )

        # Set the simulation parameters
        self.sim.dt = 1 / 120
        self.sim.render_interval = 6

        self.decimation = 6
        self.episode_length_s = 30.0
