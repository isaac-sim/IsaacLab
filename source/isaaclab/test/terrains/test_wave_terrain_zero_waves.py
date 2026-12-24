# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for wave_terrain non-positive num_waves validation."""

import numpy as np
import pytest

from isaaclab.terrains.height_field.hf_terrains import wave_terrain
from isaaclab.terrains.height_field.hf_terrains_cfg import HfWaveTerrainCfg


@pytest.mark.parametrize("num_waves", [0, -1])
def test_wave_terrain_rejects_non_positive_num_waves(num_waves: int) -> None:
    """wave_terrain must raise ValueError (not ZeroDivisionError) when cfg.num_waves <= 0."""
    cfg = HfWaveTerrainCfg(
        size=(4.0, 4.0),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        amplitude_range=(0.1, 0.2),
        num_waves=num_waves,
    )
    with pytest.raises(ValueError, match="positive integer"):
        wave_terrain(0.5, cfg)


def test_wave_terrain_accepts_positive_num_waves() -> None:
    """wave_terrain generates a mesh list and 3D origin when cfg.num_waves > 0."""
    cfg = HfWaveTerrainCfg(
        size=(4.0, 4.0),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        amplitude_range=(0.1, 0.2),
        num_waves=2,
    )
    meshes, origin = wave_terrain(0.5, cfg)
    assert isinstance(meshes, list)
    assert len(meshes) == 1
    assert origin.shape == (3,)
    assert np.isfinite(origin).all()
