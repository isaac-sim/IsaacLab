# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole balancing from a camera: the policy sees the last two RGB frames, the critic the joint state."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_ov.renderers import RtxMinimalShadingMode, RtxRenderMode

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import CameraCfg, ExposureCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from .cartpole_env_cfg import TASK as STATE_TASK
from .cartpole_env_cfg import CartpoleEnvCfg, CartpoleSceneCfg, pole, reset_joints

IMAGE_SIZE = 96
FRAMES = 2
MEAN = (0.018, 0.016, 0.011)

camera = mdp2.Entity("camera")


@configclass
class CartpoleCameraSceneCfg(CartpoleSceneCfg):
    """The cart-pole without its ground, which would hide it, filmed from the side on black."""

    ground = None
    # Neutral exposure renders linear radiance, so the light is far dimmer than for RTX's default exposure.
    distant_light = AssetBaseCfg(
        prim_path="/World/DistantLight",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(-0.1464466, -0.3535534, -0.3535534, 0.8535534)),
        spawn=sim_utils.DistantLightCfg(color=(1.0, 1.0, 1.0), intensity=1.5),
    )
    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(-5.0, 0.0, 2.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)
        ),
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
        "policy": mdp2.ObservationGroup(
            terms={
                "image": mdp2.Observation(
                    mdp.image_rgb,
                    inputs={"image": camera.rgb},
                    params={"mean": MEAN},
                    history_length=FRAMES,
                )
            },
            shape=(3 * FRAMES, IMAGE_SIZE, IMAGE_SIZE),
        ),
        "critic": STATE_TASK.observations["policy"],
    },
    events={
        **STATE_TASK.events,
        "reset_pole_position": reset_joints(
            pole, (-0.125 * math.pi, 0.125 * math.pi), (-0.25 * math.pi, 0.25 * math.pi)
        ),
    },
)


@configclass
class CartpoleCameraEnvCfg(CartpoleEnvCfg):
    """Configuration of the Cartpole camera environment."""

    scene: CartpoleCameraSceneCfg = CartpoleCameraSceneCfg(num_envs=512, env_spacing=20.0)
    task: mdp2.TaskCfg = TASK
