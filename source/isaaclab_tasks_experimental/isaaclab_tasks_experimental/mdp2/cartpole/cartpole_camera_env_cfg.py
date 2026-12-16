# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole balancing from a camera: the policy sees the last two RGB frames, the critic the joint state."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp, uses
from isaaclab_ov.renderers import RtxMinimalShadingMode, RtxRenderMode

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from . import cartpole_env_cfg as shared
from .cartpole_env_cfg import CartpoleEnvCfg, CartpoleSceneCfg, pole

IMAGE_SIZE = 96
FRAMES = 2
MEAN = (0.019, 0.016, 0.011)

camera = mdp2.Entity("camera")


@configclass
class CartpoleCameraSceneCfg(CartpoleSceneCfg):
    ground = None
    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(-5.0, 0.0, 2.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        background_color=(0.0, 0.0, 0.0),
        render_settings={
            "omni:rtx:rendermode": ("Token", RtxRenderMode.MINIMAL.value),
            "omni:rtx:minimal:mode": ("Int", int(RtxMinimalShadingMode.FULL_MDL)),
        },
        renderer_cfg=MultiBackendRendererCfg(),
    )


@configclass
class PolicyCfg(mdp2.ObservationGroupCfg):
    image = mdp2.Observation(
        mdp.image_rgb,
        inputs={"image": camera.rgb},
        params={"mean": MEAN},
        history_length=FRAMES,
    )
    shape = (3 * FRAMES, IMAGE_SIZE, IMAGE_SIZE)


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    critic: shared.ObservationsCfg.PolicyCfg = shared.ObservationsCfg.PolicyCfg()


@configclass
class EventsCfg(shared.EventsCfg):
    reset_pole_position = uses.reset_joints(
        pole, (-0.125 * math.pi, 0.125 * math.pi), (-0.25 * math.pi, 0.25 * math.pi)
    )


@configclass
class CartpoleCameraTaskCfg(shared.CartpoleTaskCfg):
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()


TASK = CartpoleCameraTaskCfg()


@configclass
class CartpoleCameraEnvCfg(CartpoleEnvCfg):
    scene: CartpoleCameraSceneCfg = CartpoleCameraSceneCfg(num_envs=512, env_spacing=20.0)
    task: CartpoleCameraTaskCfg = TASK
    images: dict[str, ImageViewCfg] = {"camera/rgb": ImageViewCfg(source="camera", envs=tuple(range(16)))}
