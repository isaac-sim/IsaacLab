# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the validation of :class:`~isaaclab.sensors.camera.CameraCfg`."""

import re

import pytest

from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import validate

pytestmark = pytest.mark.unit

_SPP = "omni:rtx:rtpt:spp"


def _make_cfg(setting) -> CameraCfg:
    return CameraCfg(
        prim_path="/World/Camera", width=4, height=4, spawn=PinholeCameraCfg(), render_settings={_SPP: setting}
    )


@pytest.mark.parametrize("setting", [("Int", 100), ["Int", 100]], ids=["tuple", "list"])
def test_camera_cfg_accepts_a_render_setting_pair(setting):
    """A tuple from Python code and a list from a command-line override are both valid pairs."""
    validate(_make_cfg(setting))


@pytest.mark.parametrize(
    "setting",
    # A shell that strips the inner quotes of "...=['Int',100]" gives the string. The others have no type name.
    ["[Int,100]", 100, ("Int",)],
    ids=["unquoted-string", "bare-value", "no-value"],
)
def test_camera_cfg_rejects_a_render_setting_that_is_no_pair(setting):
    """A render setting that is no pair fails at validation, with its name and value, not at the camera start."""
    expected = (
        f"Camera render setting '{_SPP}' must be a pair of a USD type name and a value,"
        f" such as ('Int', 100), not {setting!r}."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        validate(_make_cfg(setting))
