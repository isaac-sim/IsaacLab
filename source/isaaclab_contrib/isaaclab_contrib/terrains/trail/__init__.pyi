# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

__all__ = [
    "Curriculum",
    "Sampler",
    "spawn_trail_material",
    "sweep",
    "trail_terrain",
    "TrailColorCfg",
    "TrailColorsCfg",
    "TrailConstantRollCfg",
    "TrailDecorationsCfg",
    "TrailDropsCfg",
    "TrailFeatureCfg",
    "TrailJumpsCfg",
    "TrailLoopsCfg",
    "TrailMaterialCfg",
    "TrailNoiseDeformationCfg",
    "TrailParallelRampsCfg",
    "TrailRampsCfg",
    "TrailRippleDeformationCfg",
    "TrailRootsCfg",
    "TrailSegment",
    "TrailSineCurvesCfg",
    "TrailSineDeformationCfg",
    "TrailSineRollCfg",
    "TrailSkinnyCfg",
    "TrailSlalomCfg",
    "TrailSlopeDeformationCfg",
    "TrailStairsCfg",
    "TrailStonesCfg",
    "TrailTerrainCfg",
    "TrailWallsCfg",
    "TrailWavesCfg",
    "TrailWingsCfg",
]

from .features import TrailSegment
from .features_cfg import (
    TrailDropsCfg,
    TrailJumpsCfg,
    TrailLoopsCfg,
    TrailParallelRampsCfg,
    TrailRampsCfg,
    TrailRootsCfg,
    TrailSineCurvesCfg,
    TrailSkinnyCfg,
    TrailSlalomCfg,
    TrailStairsCfg,
    TrailStonesCfg,
    TrailWavesCfg,
    TrailWingsCfg,
)
from .trail_terrains import Sampler, spawn_trail_material, sweep, trail_terrain
from .trail_terrains_cfg import (
    Curriculum,
    TrailColorCfg,
    TrailColorsCfg,
    TrailConstantRollCfg,
    TrailDecorationsCfg,
    TrailFeatureCfg,
    TrailMaterialCfg,
    TrailNoiseDeformationCfg,
    TrailRippleDeformationCfg,
    TrailSineDeformationCfg,
    TrailSineRollCfg,
    TrailSlopeDeformationCfg,
    TrailTerrainCfg,
    TrailWallsCfg,
)
