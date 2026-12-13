# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka stack from a wrist camera: the policy sees the wrist RGB and the arm, the critic the full state."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_ov.renderers import RtxMinimalShadingMode, RtxRenderMode

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg, ExposureCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from .franka_env_cfg import TASK as STATE_TASK
from .franka_env_cfg import FrankaStackEnvCfg, FrankaStackSceneCfg

IMAGE_SIZE = 64

wrist_camera = mdp2.Entity("wrist_camera")


@configclass
class FrankaStackCameraSceneCfg(FrankaStackSceneCfg):
    light = AssetBaseCfg(
        prim_path="/World/Light",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(-0.1464466, -0.3535534, -0.3535534, 0.8535534)),
        spawn=sim_utils.DistantLightCfg(intensity=1.5),
    )
    wrist_camera: CameraCfg = CameraCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/panda_link5"
            "/panda_link6/panda_link7/panda_hand/wrist_camera"
        ),
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(pos=(0.1, 0.0, 0.02), rot=(-0.144, -0.144, 0.6923, 0.6923), convention="ros"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.01, 2.0)),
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


TASK = replace(
    STATE_TASK,
    observations={
        "policy": {
            name: STATE_TASK.observations["policy"][name]
            for name in ("joint_pos", "joint_vel", "gripper", "hand_pose_b", "actions")
        },
        "image": mdp2.ObservationGroup(
            terms={
                "wrist": mdp2.Observation(
                    mdp.image_rgb, inputs={"image": wrist_camera.rgb}, params={"mean": (0.5, 0.5, 0.5)}
                )
            },
            shape=(3, IMAGE_SIZE, IMAGE_SIZE),
        ),
        "critic": STATE_TASK.observations["policy"],
    },
)


@configclass
class FrankaStackCameraEnvCfg(FrankaStackEnvCfg):
    scene: FrankaStackCameraSceneCfg = FrankaStackCameraSceneCfg(num_envs=1024, env_spacing=2.5)
    task: mdp2.TaskCfg = TASK
    images: dict[str, ImageViewCfg] = {"wrist_camera/rgb": ImageViewCfg(source="wrist_camera", envs=tuple(range(16)))}
