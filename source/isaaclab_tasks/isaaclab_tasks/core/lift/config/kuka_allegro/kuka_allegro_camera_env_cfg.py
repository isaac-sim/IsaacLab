# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Camera (vision) variants of the KukaAllegro Lift and Reorient tasks.

Each task is exposed as a :class:`~isaaclab_tasks.utils.PresetCfg` whose ``single_camera`` /
``duo_camera`` variants add base (and wrist) cameras plus the matching image observations on top of
the state env config in :mod:`.kuka_allegro_env_cfg`. The camera data type / resolution and
renderer backend remain ``presets=`` selectable through the camera configs.
"""

from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

from .camera_cfg import (
    BaseTiledCameraCfg,
    DuoCameraObservationsCfg,
    SingleCameraObservationsCfg,
    WristTiledCameraCfg,
)
from .kuka_allegro_env_cfg import (
    KukaAllegroLiftEnvCfg,
    KukaAllegroReorientEnvCfg,
    KukaAllegroSceneCfg,
)

_SCENE_KWARGS = {
    "num_envs": 4096,
    "env_spacing": 3,
}


@configclass
class SingleCameraSceneCfg(KukaAllegroSceneCfg):
    """KukaAllegro scene with a single base-mounted camera."""

    base_camera: CameraCfg = BaseTiledCameraCfg()


_OVRTX_RGB64_RENDERER_CFG = OVRTXRendererCfg(initial_max_envs_per_render_product=4096)
_REORIENT_RGB64_CAMERA_CFG = replace(
    BaseTiledCameraCfg().rgb64,
    renderer_cfg=MultiBackendRendererCfg(rtx=_OVRTX_RGB64_RENDERER_CFG, ovrtx=_OVRTX_RGB64_RENDERER_CFG),
)


@configclass
class ReorientSingleCameraSceneCfg(SingleCameraSceneCfg):
    """Start large RGB64 OVRTX renders in smaller groups for KukaAllegro Reorient."""

    base_camera: CameraCfg = BaseTiledCameraCfg(rgb64=_REORIENT_RGB64_CAMERA_CFG, default=_REORIENT_RGB64_CAMERA_CFG)


@configclass
class DuoCameraSceneCfg(KukaAllegroSceneCfg):
    """KukaAllegro scene with base-mounted and wrist-mounted cameras."""

    base_camera: CameraCfg = BaseTiledCameraCfg()
    wrist_camera: CameraCfg = WristTiledCameraCfg()


def _camera_env(
    base_cls: type[KukaAllegroReorientEnvCfg], scene_cls: type[KukaAllegroSceneCfg], obs_cls: type
) -> KukaAllegroReorientEnvCfg:
    """Build a camera env config by swapping a camera scene and image observations onto a state env."""
    return base_cls(scene=scene_cls(**_SCENE_KWARGS), observations=obs_cls())


@configclass
class KukaAllegroReorientCameraEnvCfg(PresetCfg):
    """Camera variants of the Kuka-Allegro reorientation environment."""

    single_camera = _camera_env(KukaAllegroReorientEnvCfg, ReorientSingleCameraSceneCfg, SingleCameraObservationsCfg)
    duo_camera = _camera_env(KukaAllegroReorientEnvCfg, DuoCameraSceneCfg, DuoCameraObservationsCfg)
    default = single_camera


@configclass
class KukaAllegroLiftCameraEnvCfg(PresetCfg):
    """Camera variants of the Kuka-Allegro lifting environment."""

    single_camera = _camera_env(KukaAllegroLiftEnvCfg, SingleCameraSceneCfg, SingleCameraObservationsCfg)
    duo_camera = _camera_env(KukaAllegroLiftEnvCfg, DuoCameraSceneCfg, DuoCameraObservationsCfg)
    default = single_camera
