# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the validation of :class:`~isaaclab.sensors.camera.CameraCfg`."""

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
    # A shell that strips the inner quotes of "...=['Int',100]" gives the string.
    # The bare value has no type name, and ('Int',) has no value.
    ["[Int,100]", 100, ("Int",)],
    ids=["unquoted-string", "bare-value", "no-value"],
)
def test_camera_cfg_rejects_a_render_setting_that_is_not_a_pair(setting):
    """A render setting that is not a pair fails at validation, with its name and value, not at the camera start."""
    with pytest.raises(ValueError) as error:
        validate(_make_cfg(setting))
    assert repr(_SPP) in str(error.value)
    assert f"not {setting!r}." in str(error.value)
