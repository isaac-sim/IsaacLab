# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cartpole balancing from a camera: the policy sees the last two RGB frames, the critic the joint state."""

import math

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.renderers import NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace

from .cartpole_env_cfg import TASK as STATE_TASK
from .cartpole_env_cfg import CartpoleEnvCfg, CartpoleSceneCfg, pole, reset_joints

IMAGE_SIZE = 96
FRAMES = 2

camera = mdp2.Entity("camera")


@configclass
class CartpoleCameraSceneCfg(CartpoleSceneCfg):
    """The cart-pole without its ground, which would hide it, filmed from the side."""

    ground = None
    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(-5.0, 0.0, 2.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)
        ),
        width=IMAGE_SIZE,
        height=IMAGE_SIZE,
        renderer_cfg=NewtonWarpRendererCfg(),
    )


TASK = replace(
    STATE_TASK,
    observations={
        "policy": mdp2.ObservationGroup(
            terms={
                "image": mdp2.Observation(
                    mdp.image_rgb,
                    inputs={"image": camera.rgb},
                    params={"mean": (0.935,) * 3},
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
