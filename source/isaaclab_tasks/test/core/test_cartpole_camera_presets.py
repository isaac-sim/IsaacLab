# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer/data-type preset compatibility for the cartpole camera tasks.

The Newton Warp renderer cannot produce the ``simple_shading_*`` data types, which the tasks
offer as an independent ``presets=`` selector. Preset resolution and ``validate()`` are pure
config operations, so no simulator is launched here.
"""

import pytest

from isaaclab.utils import validate

from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleDirectCameraEnvCfg,
)
from isaaclab_tasks.core.cartpole.cartpole_manager_camera_env_cfg import (
    CartpoleCameraEnvCfg as CartpoleManagerCameraEnvCfg,
)
from isaaclab_tasks.utils.hydra import resolve_presets


def test_newton_renderer_rejects_simple_shading():
    """The Newton Warp renderer cannot shade, so this combination must not resolve."""
    cfg = resolve_presets(CartpoleDirectCameraEnvCfg(), {"newton_warp", "simple_shading_full_mdl"})
    with pytest.raises(ValueError, match="simple_shading_full_mdl"):
        validate(cfg)


@pytest.mark.parametrize(
    ("cfg_cls", "renderer_preset", "data_type"),
    [
        (
            CartpoleDirectCameraEnvCfg,
            "isaacsim_rtx",
            "simple_shading_constant_diffuse",
        ),
        (CartpoleDirectCameraEnvCfg, "ovrtx", "simple_shading_diffuse_mdl"),
        (CartpoleManagerCameraEnvCfg, "isaacsim_rtx", "simple_shading_full_mdl"),
        (CartpoleManagerCameraEnvCfg, "ovrtx", "simple_shading_full_mdl"),
    ],
)
def test_rtx_renderers_accept_simple_shading(cfg_cls, renderer_preset, data_type):
    """Simple-shading selectors retain their requested outputs with either RTX backend."""
    cfg = resolve_presets(cfg_cls(), {renderer_preset, data_type})
    validate(cfg)
    assert cfg.scene.tiled_camera.data_types == [data_type]


def test_newton_renderer_accepts_supported_data_types():
    """The guard must not reject data types the Newton Warp renderer does publish."""
    cfg = resolve_presets(CartpoleManagerCameraEnvCfg(), {"newton_warp", "rgb"})
    validate(cfg)  # must not raise
