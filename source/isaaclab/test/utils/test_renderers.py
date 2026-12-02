# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for renderer-related utility helpers."""

import pytest

from isaaclab.utils.renderers import isaac_rtx_per_env_scene_partition_enabled

_ENV_VAR = "ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION"


@pytest.mark.parametrize(("value", "expected"), [(None, True), ("0", False), ("1", True)])
def test_scene_partitioning_env_override(monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool) -> None:
    """Scene partitioning is enabled by default; explicit binary environment values control it."""
    if value is None:
        monkeypatch.delenv(_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(_ENV_VAR, value)

    assert isaac_rtx_per_env_scene_partition_enabled() is expected

    # invalid values fail instead of silently disabling partitioning
    for invalid in ("", "true", "yes", "on", "2"):
        monkeypatch.setenv(_ENV_VAR, invalid)
        with pytest.raises(ValueError, match=f"Invalid value for {_ENV_VAR}"):
            isaac_rtx_per_env_scene_partition_enabled()
