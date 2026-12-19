# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import os
import warnings

import isaaclab.sim as sim_utils
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.sensors import CameraCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import clone, configclass

from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from . import stack_joint_pos_env_cfg

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip


def absolute_gripper_action(close_position: float) -> mdp.AbsBinaryJointPositionActionCfg:
    """Map measured finger positions in metres to parallel gripper commands."""
    return mdp.AbsBinaryJointPositionActionCfg(
        asset_name="robot",
        threshold=0.030,
        joint_names=["left_gripper_.*_joint"],
        open_command_expr={"left_gripper_.*_joint": 0.035},
        close_command_expr={"left_gripper_.*_joint": close_position},
    )


##
# Visuomotor Env for VLA Policy Close-loop Evaluation
##
@configclass
class GalbotLeftArmCubeStackVisuomotorEnvCfg(stack_joint_pos_env_cfg.GalbotLeftArmCubeStackEnvCfg):
    def validate_config(self):
        """Check for invalid renderer/data-type combinations after preset resolution."""

        warp_supported = {"rgb", "depth", "distance_to_image_plane"}
        for cam_attr in ("right_wrist_cam", "left_wrist_cam", "ego_cam", "front_cam"):
            cam = getattr(self.scene, cam_attr, None)
            if cam is None:
                continue
            renderer_type = getattr(getattr(cam, "renderer_cfg", None), "renderer_type", None)
            if renderer_type in ("newton_warp", "newton_optix"):
                unsupported = set(cam.data_types) - warp_supported
                if unsupported:
                    raise ValueError(
                        f"Warp renderer only supports data types {sorted(warp_supported)}, "
                        f"but '{cam_attr}' is configured with unsupported types: {sorted(unsupported)}. "
                        "Choose a compatible preset, e.g. presets=newton_warp,rgb128."
                    )

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Use keyboard and spacemouse teleop instead of the inherited XR pipeline.
        self.isaac_teleop = None
        self.teleop_devices = DevicesCfg(
            devices={
                "keyboard": Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05),
                "spacemouse": Se3SpaceMouseCfg(pos_sensitivity=0.05, rot_sensitivity=0.05),
            }
        )

        # Set the simulation parameters
        self.sim.dt = 1 / 60
        self.sim.render_interval = 6

        self.decimation = 3
        self.episode_length_s = 30.0

        # Set left and right wrist cameras for VLA policy training
        self.scene.right_wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_arm_camera_sim_view_frame/right_camera",
            update_period=0.0333,
            height=256,
            width=256,
            data_types=["rgb", "distance_to_image_plane"],
            renderer_cfg=MultiBackendRendererCfg(default=MultiBackendRendererCfg().rtx),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
            offset=CameraCfg.OffsetCfg(rot=(-0.5, 0.5, -0.5, 0.5), convention="ros"),
        )

        self.scene.left_wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/left_arm_camera_sim_view_frame/left_camera",
            update_period=0.0333,
            height=256,
            width=256,
            data_types=["rgb", "distance_to_image_plane"],
            renderer_cfg=MultiBackendRendererCfg(default=MultiBackendRendererCfg().rtx),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
            offset=CameraCfg.OffsetCfg(rot=(-0.5, 0.5, -0.5, 0.5), convention="ros"),
        )

        # Set ego view camera
        self.scene.ego_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/head_camera_sim_view_frame/head_camera",
            update_period=0.0333,
            height=256,
            width=256,
            data_types=["rgb", "distance_to_image_plane"],
            renderer_cfg=MultiBackendRendererCfg(default=MultiBackendRendererCfg().rtx),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
            offset=CameraCfg.OffsetCfg(rot=(-0.5, 0.5, -0.5, 0.5), convention="ros"),
        )

        # Set front view camera
        self.scene.front_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/front_camera",
            update_period=0.0333,
            height=256,
            width=256,
            data_types=["rgb", "distance_to_image_plane"],
            renderer_cfg=MultiBackendRendererCfg(default=MultiBackendRendererCfg().rtx),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
            offset=CameraCfg.OffsetCfg(pos=(1.0, 0.0, 0.6), rot=(0.5963, 0.5963, -0.3799, -0.3799), convention="ros"),
        )

        marker_right_camera_cfg = clone(FRAME_MARKER_CFG)
        marker_right_camera_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_right_camera_cfg.prim_path = "/Visuals/FrameTransformerRightCamera"

        self.scene.right_arm_camera_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            debug_vis=False,
            visualizer_cfg=marker_right_camera_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/right_arm_camera_sim_view_frame",
                    name="right_camera",
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, 0.0],
                        rot=(-0.5, 0.5, -0.5, 0.5),
                    ),
                ),
            ],
        )

        marker_left_camera_cfg = clone(FRAME_MARKER_CFG)
        marker_left_camera_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_left_camera_cfg.prim_path = "/Visuals/FrameTransformerLeftCamera"

        self.scene.left_arm_camera_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            debug_vis=False,
            visualizer_cfg=marker_left_camera_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/left_arm_camera_sim_view_frame",
                    name="left_camera",
                    offset=OffsetCfg(
                        pos=[0.0, 0.0, 0.0],
                        rot=(-0.5, 0.5, -0.5, 0.5),
                    ),
                ),
            ],
        )

        # Set settings for camera rendering
        self.num_rerenders_on_reset = 3

        # List of image observations in policy observations
        self.image_obs_list = ["ego_cam", "left_wrist_cam", "right_wrist_cam"]


##
# Task Env for VLA Policy Close-loop Evaluation (in Joint Space)
##


@configclass
class GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg(GalbotLeftArmCubeStackVisuomotorEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        if "USE_RELATIVE_MODE" in os.environ:
            warnings.warn(
                "This Galbot policy expects joint positions. Unset USE_RELATIVE_MODE. "
                "For wrist control use IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel.",
                FutureWarning,
                stacklevel=2,
            )

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["left_arm_joint.*"], scale=1.0, use_default_offset=False
        )
        # Keep the close target near the 0.0235 m positions in the joint policy data.
        self.actions.gripper_action = absolute_gripper_action(close_position=0.023)
