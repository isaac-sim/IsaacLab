# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.galbot import GALBOT_ONE_CHARLIE_HIGH_PD_CFG

from .stack_joint_pos_env_cfg import GalbotLeftArmCubeStackEnvCfg
from .stack_visuomotor_env_cfg import (
    GalbotLeftArmCubeStackVisuomotorEnvCfg,
    absolute_gripper_action,
)


def configure_relative_teleop(cfg: GalbotLeftArmCubeStackEnvCfg) -> None:
    """Sample Galbot teleoperation commands at 20 Hz."""
    cfg.sim.dt = 1 / 60
    cfg.sim.render_interval = 6
    cfg.decimation = 3
    cfg.episode_length_s = 30.0
    # Relative commands come from the keyboard or SpaceMouse instead of the XR pipeline.
    cfg.isaac_teleop = None
    cfg.teleop_devices = DevicesCfg(
        devices={
            "keyboard": Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05, sim_device=cfg.sim.device),
            "spacemouse": Se3SpaceMouseCfg(pos_sensitivity=0.05, rot_sensitivity=0.05, sim_device=cfg.sim.device),
        }
    )


@configclass
class IKRelGalbotLeftArmCubeStackEnvCfg(GalbotLeftArmCubeStackEnvCfg):
    """Galbot left-arm cube stacking with relative end-effector pose commands."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _use_left_arm_ik(self)


@configclass
class IKRelGalbotLeftArmCubeStackVisuomotorEnvCfg(GalbotLeftArmCubeStackVisuomotorEnvCfg):
    """Galbot left-arm cube stacking with relative end-effector pose commands in the visuomotor camera scene."""

    def __post_init__(self) -> None:
        super().__post_init__()
        _use_left_arm_ik(self)


@configclass
class IKRelGalbotLeftArmAbsGripperVisuomotorEnvCfg(IKRelGalbotLeftArmCubeStackVisuomotorEnvCfg):
    """Use relative end-effector commands with absolute finger positions in metres."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # Leave 1 mm of travel past contact to hold the cube during transport.
        self.actions.gripper_action = absolute_gripper_action(close_position=0.022)


def _use_left_arm_ik(cfg: GalbotLeftArmCubeStackEnvCfg) -> None:
    """Drive the left arm with relative end-effector pose commands through differential IK."""
    cfg.scene.robot = replace(
        GALBOT_ONE_CHARLIE_HIGH_PD_CFG, prim_path=cfg.scene.robot.prim_path, body_ordering=cfg.scene.robot.body_ordering
    )
    cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["left_arm_joint.*"],
        body_name="left_gripper_tcp_link",
        # Bound the translation per control step for teleoperation and replay alike.
        clip={"pos_.*": (-0.018, 0.018)},
        # Leave room for drive tracking error when the requested pose is outside the arm's reach.
        clip_to_soft_joint_limits=True,
        # Steer away early so the arm can reach around a stop instead of holding a clipped pose.
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=True, ik_method="dls", joint_limit_avoidance_gain=0.01
        ),
    )
    configure_relative_teleop(cfg)
