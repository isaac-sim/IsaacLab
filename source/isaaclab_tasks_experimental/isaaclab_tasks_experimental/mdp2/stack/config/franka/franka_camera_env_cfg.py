# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka stack from fixed and wrist RGB cameras, with a privileged state critic."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_ov.renderers import RtxMinimalShadingMode, RtxRenderMode

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg, ExposureCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from . import franka_env_cfg as shared
from .franka_env_cfg import (
    GENERATORS,
    FrankaStackEnvCfg,
    FrankaStackSceneCfg,
    generator,
    in_hand,
    on_table,
    reset_bank,
    under_tool,
)
from .franka_env_cfg import TASK as STATE_TASK

IMAGE_SIZE = 96
WRIST_IMAGE_SIZE = 64

camera = mdp2.Entity("camera")
wrist_camera = mdp2.Entity("wrist_camera")


@configclass
class FrankaStackCameraSceneCfg(FrankaStackSceneCfg):
    """Fixed and wrist RGB views of the Franka workspace."""

    # Neutral exposure maps unit radiance to white.
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1.0))
    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(
            pos=(0.95, 0.0, 0.45),
            rot=(0.6468172068, 0.6468172068, -0.2857052694, -0.2857052694),
            convention="ros",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, clipping_range=(0.01, 2.0)),
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        background_color=(0.0, 0.0, 0.0),
        exposure=ExposureCfg(mode="neutral"),
        render_settings={
            "omni:rtx:rendermode": ("Token", RtxRenderMode.MINIMAL.value),
            "omni:rtx:minimal:mode": ("Int", int(RtxMinimalShadingMode.FULL_MDL)),
        },
        renderer_cfg=MultiBackendRendererCfg(),
    )

    wrist_camera: CameraCfg = replace(
        camera,
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/"
            "panda_link4/panda_link5/panda_link6/panda_link7/panda_hand/wrist_camera"
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.1, 0.0, 0.02), rot=(-0.144, -0.144, 0.6923, 0.6923), convention="ros"),
        spawn=replace(camera.spawn, focal_length=12.0),
        width=WRIST_IMAGE_SIZE,
        height=WRIST_IMAGE_SIZE,
        update_latest_camera_pose=True,
    )


CAMERA_GENERATORS = {
    **GENERATORS,
    "lower_2": generator(
        (0.075, 0.095),
        grasped=True,
        cube_2=in_hand("cube_2"),
        cube_1=under_tool("cube_1", xy_range=0.01),
        cube_3=on_table("cube_3"),
    ),
}


@configclass
class PolicyCfg:
    joint_pos = STATE_TASK.observations.policy.joint_pos
    joint_vel = STATE_TASK.observations.policy.joint_vel
    gripper = STATE_TASK.observations.policy.gripper
    hand_pose_b = STATE_TASK.observations.policy.hand_pose_b
    gripper_command = mdp2.Observation(mdp.value, inputs={"value": mdp2.term_state("actions.gripper", "closed")})
    actions = STATE_TASK.observations.policy.actions


@configclass
class ImageCfg(mdp2.ObservationGroupCfg):
    rgb = mdp2.Observation(mdp.image_rgb, inputs={"image": camera.rgb}, params={"mean": (0.5, 0.5, 0.5)})
    shape = (3, IMAGE_SIZE, IMAGE_SIZE)


@configclass
class WristImageCfg(mdp2.ObservationGroupCfg):
    rgb = mdp2.Observation(mdp.image_rgb, inputs={"image": wrist_camera.rgb}, params={"mean": (0.5, 0.5, 0.5)})
    shape = (3, WRIST_IMAGE_SIZE, WRIST_IMAGE_SIZE)


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    image: ImageCfg = ImageCfg()
    wrist_image: WristImageCfg = WristImageCfg()
    critic: shared.PolicyCfg = shared.PolicyCfg()


@configclass
class EventsCfg:
    reset = reset_bank(CAMERA_GENERATORS, num_states=2048)


@configclass
class FrankaStackCameraTaskCfg(shared.FrankaStackTaskCfg):
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()


TASK = FrankaStackCameraTaskCfg()


@configclass
class FrankaStackCameraEnvCfg(FrankaStackEnvCfg):
    """Stack from RGB and proprioception with a privileged state critic."""

    scene: FrankaStackCameraSceneCfg = FrankaStackCameraSceneCfg(num_envs=1024, env_spacing=2.5)
    task: FrankaStackCameraTaskCfg = TASK
    images: dict[str, ImageViewCfg] = {
        "camera/rgb": ImageViewCfg(source="camera"),
        "wrist_camera/rgb": ImageViewCfg(source="wrist_camera"),
    }
