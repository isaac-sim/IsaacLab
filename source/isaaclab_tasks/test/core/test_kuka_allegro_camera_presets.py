# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for KukaAllegro camera preset resolution."""

import pytest
from isaaclab_ov.renderers import OVRTXRendererCfg

from isaaclab_tasks.core.lift.config.kuka_allegro.kuka_allegro_camera_env_cfg import KukaAllegroReorientCameraEnvCfg
from isaaclab_tasks.utils.hydra import resolve_presets


@pytest.mark.parametrize(
    "presets, initial_limit",
    [
        (("single_camera", "ovrtx", "rgb64"), 4096),
        (("single_camera", "rtx"), 4096),
        (("duo_camera", "ovrtx", "rgb64"), None),
        (("single_camera", "ovrtx", "rgb128"), None),
    ],
)
def test_reorient_camera_resolves_initial_ovrtx_product_limit(presets, initial_limit):
    """Only the single RGB64 camera requests the lower-memory OVRTX layout."""
    env_cfg = resolve_presets(KukaAllegroReorientCameraEnvCfg(), ("cube", "newton_mjwarp", *presets))
    renderer_cfg = env_cfg.scene.base_camera.renderer_cfg
    assert isinstance(renderer_cfg, OVRTXRendererCfg)
    assert renderer_cfg.initial_max_envs_per_render_product == initial_limit
