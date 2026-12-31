# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Architecture gates for declarative renderer construction."""

import pytest

from isaaclab.utils.string import ResolvableString

pytestmark = [pytest.mark.integration, pytest.mark.rendering]


@pytest.mark.parametrize(
    "module_name,cfg_name,implementation",
    [
        ("isaaclab_newton.renderers", "NewtonWarpRendererCfg", "NewtonWarpRenderer"),
        ("isaaclab_ov.renderers", "OVRTXRendererCfg", "OVRTXRenderer"),
    ],
)
def test_renderer_cfg_names_its_implementation(module_name, cfg_name, implementation):
    """Every concrete renderer cfg resolves the class used by ``instantiate(cfg)``."""
    cfg_type = getattr(pytest.importorskip(module_name), cfg_name)
    cfg = cfg_type()
    assert "supported_outputs" not in cfg.to_dict()
    assert "render_settings_type" not in cfg.to_dict()
    assert isinstance(cfg.class_type, ResolvableString)
    assert cfg.class_type.__name__ == implementation
