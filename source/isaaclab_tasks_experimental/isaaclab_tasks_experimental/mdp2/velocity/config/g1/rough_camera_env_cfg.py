# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity tracking on rough terrain from a depth camera, distilled from the height-scan policy.

The student sees a history of proprioception without the base velocity, and the last depth images. The second camera
gives the mirror image of the first, which the symmetry augmentation needs.
"""

import math

from isaaclab_experimental import mdp2

from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from ... import mdp as velocity
from ... import velocity_env_cfg as shared
from . import rough_env_cfg as rough

IMAGE_HEIGHT = 38
IMAGE_WIDTH = 64
FRAMES = 3
MAX_DEPTH = 3.0
FOCAL_LENGTH = 1.93
HORIZONTAL_FOV = math.radians(87.0)

depth_camera = mdp2.Entity("depth_camera")
depth_camera_mirror = mdp2.Entity("depth_camera_mirror")


@configclass
class G1RoughCameraSceneCfg(rough.G1RoughSceneCfg):
    depth_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/depth_camera",
        offset=CameraCfg.OffsetCfg(pos=(0.0576, 0.0175, 0.4299), rot=(0.9150, 0.0, -0.4035, 0.0), convention="world"),
        data_types=["distance_to_image_plane"],
        spawn=PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=2.0 * FOCAL_LENGTH * math.tan(HORIZONTAL_FOV / 2.0),
            clipping_range=(0.05, 10.0),
        ),
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT,
        update_latest_camera_pose=True,
        renderer_cfg=MultiBackendRendererCfg(),
    )
    depth_camera_mirror = replace(
        depth_camera,
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/depth_camera_mirror",
        offset=replace(depth_camera.offset, pos=(0.0576, -0.0175, 0.4299)),
    )


@configclass
class ProprioHistoryCfg(shared.PolicyCfg):
    base_lin_vel = None

    def __post_init__(self):
        for name, term in vars(self).items():
            if term is not None:
                setattr(self, name, replace(term, history_length=5))


@configclass
class DepthCfg(mdp2.ObservationGroup):
    depth = mdp2.Observation(
        velocity.depth_image,
        inputs={"image": depth_camera.distance_to_image_plane},
        params={"max_range": MAX_DEPTH},
        history_length=FRAMES,
    )
    shape = (FRAMES, IMAGE_HEIGHT, IMAGE_WIDTH)


@configclass
class DepthMirrorCfg(DepthCfg):
    depth = replace(DepthCfg().depth, inputs={"image": depth_camera_mirror.distance_to_image_plane})


@configclass
class ObservationsCfg(rough.ObservationsCfg):
    proprio_history: ProprioHistoryCfg = ProprioHistoryCfg()
    depth: DepthCfg = DepthCfg()
    depth_mirror: DepthMirrorCfg = DepthMirrorCfg()

    def __post_init__(self):
        # The teacher labels the student's states without noise.
        for group in (self.proprio, self.height_scan):
            for name, term in vars(group).items():
                setattr(group, name, replace(term, noise=None))


@configclass
class G1RoughCameraTaskCfg(rough.G1RoughTaskCfg):
    observations: ObservationsCfg = ObservationsCfg()


@configclass
class G1RoughCameraEnvCfg(rough.G1RoughEnvCfg):
    scene: G1RoughCameraSceneCfg = G1RoughCameraSceneCfg(num_envs=4096, env_spacing=2.5)
    task: G1RoughCameraTaskCfg = G1RoughCameraTaskCfg()
    images: dict[str, ImageViewCfg] = {
        "depth_camera": ImageViewCfg(source="depth_camera", channels=("depth",), envs=tuple(range(16)))
    }
