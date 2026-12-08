# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the validation of :class:`~isaaclab.sensors.camera.CameraCfg`."""

from typing import Any

import pytest

from isaaclab.sensors.camera import CameraCfg
from isaaclab.utils import validate

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("setting", "valid"),
    [(("Int", 100), True), (["Int", 100], True), ("[Int,100]", False), (("Int",), False), ((1, 100), False)],
    ids=["tuple", "list", "string", "no-value", "non-string-type"],
)
def test_camera_cfg_render_setting_pairs(setting: Any, valid: bool) -> None:
    """Validate tuple/list pairs before startup and identify malformed settings by name and value."""
    cfg = CameraCfg(
        prim_path="/World/Camera", width=4, height=4, spawn=None, render_settings={"omni:rtx:rtpt:spp": setting}
    )
    if valid:
        validate(cfg)
    else:
        with pytest.raises(ValueError, match="Camera render setting 'omni:rtx:rtpt:spp'") as error:
            validate(cfg)
        assert f"not {setting!r}." in str(error.value)
