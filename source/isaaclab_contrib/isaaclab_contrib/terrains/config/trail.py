# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2024-2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.

"""Configuration of mountain-bike trail terrains."""

from isaaclab.terrains import TerrainGeneratorCfg

from ..trail import (
    Curriculum,
    TrailConstantRollCfg,
    TrailDecorationsCfg,
    TrailDropsCfg,
    TrailJumpsCfg,
    TrailParallelRampsCfg,
    TrailRampsCfg,
    TrailRootsCfg,
    TrailSineCurvesCfg,
    TrailSineRollCfg,
    TrailSkinnyCfg,
    TrailSlalomCfg,
    TrailStonesCfg,
    TrailTerrainCfg,
    TrailWallsCfg,
    TrailWavesCfg,
    TrailWingsCfg,
)

_DEFORMATIONS = TrailTerrainCfg().deformations
_SMOOTH = {**_DEFORMATIONS, "noise": None}
_FLAT = {**_DEFORMATIONS, "slope": None}
_SWAY = {"sine": TrailSineRollCfg(amplitude=Curriculum(0.0, (0.0, 0.15)), period=Curriculum(25.0, (25.0, 30.0)))}
_WALLS_UP = TrailWallsCfg(directions={"up": 1.0})
_TALL_CLEARANCE = TrailDecorationsCfg(overhang_clearance=10.0)

TRAIL_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(50.0, 40.0),
    border_height=0.0,
    num_rows=2,
    num_cols=4,
    difficulty_range=(0.8, 1.0),
    sub_terrains={
        # roots and rocks
        "stones": TrailTerrainCfg(
            proportion=2.4,
            width=Curriculum(2.0, (0.5, 1.5)),
            feature=TrailStonesCfg(
                length=Curriculum((0.2, 0.4), (0.2, 0.8)),
                spacing=(0.0, 0.15),
                platform_spacing=(5.0, 6.0),
                height=Curriculum(0.01, (0.03, 0.08)),
            ),
            walls=_WALLS_UP,
            roll=_SWAY,
            deformations=_SMOOTH,
        ),
        "trunks": TrailTerrainCfg(
            proportion=1.2,
            width=Curriculum(2.0, (0.5, 1.5)),
            feature=TrailRootsCfg(
                length=(0.3, 0.5),
                spacing=(2.0, 6.0),
                platform_spacing=(0.0, 2.0),
                height=Curriculum(0.01, (0.03, 0.2)),
                amplitude_x=Curriculum(0.0, (0.0, 0.2)),
                amplitude_z=Curriculum(0.0, (0.0, 0.02)),
                period=(0.5, 2.0),
            ),
            walls=_WALLS_UP,
            roll=_SWAY,
            deformations=_SMOOTH,
        ),
        "roots": TrailTerrainCfg(
            proportion=2.4,
            width=Curriculum(2.0, (0.5, 1.0)),
            feature=TrailRootsCfg(
                length=(0.18, 0.25),
                spacing=(0.4, 3.0),
                platform_spacing=(0.0, 2.0),
                height=Curriculum(0.01, (0.03, 0.1)),
                amplitude_x=Curriculum(0.0, (0.0, 0.2)),
                amplitude_z=Curriculum(0.0, (0.0, 0.03)),
                period=(0.3, 1.5),
            ),
            walls=_WALLS_UP,
            deformations=_SMOOTH,
        ),
        # drops
        "drops": TrailTerrainCfg(
            proportion=0.25,
            width=Curriculum(2.0, (0.5, 1.5)),
            feature=TrailDropsCfg(
                length=Curriculum((5.5, 6.0), (4.5, 5.0)),
                spacing=(4.0, 7.0),
                platform_spacing=(1.0, 5.0),
                amplitude=Curriculum(0.0, (1.0, 1.9)),
            ),
            decorations=_TALL_CLEARANCE,
        ),
        "parallel_ramps": TrailTerrainCfg(
            proportion=1.875,
            width=Curriculum(2.0, (1.8, 2.5)),
            feature=TrailParallelRampsCfg(
                length=Curriculum((1.0, 1.5), (2.0, 4.0)),
                spacing=(4.0, 7.0),
                platform_spacing=(1.0, 5.0),
                height=Curriculum(0.0, (0.4, 0.7)),
            ),
        ),
        "ramps": TrailTerrainCfg(
            proportion=0.375,
            width=Curriculum(2.0, (1.0, 2.0)),
            feature=TrailRampsCfg(
                length=Curriculum((1.0, 1.5), (2.5, 3.0)),
                spacing=(4.0, 7.0),
                platform_spacing=(1.0, 6.0),
                height=Curriculum(0.0, (0.3, 0.7)),
            ),
        ),
        # waves
        "pits": TrailTerrainCfg(
            proportion=0.3,
            width=Curriculum(2.0, (0.5, 1.5)),
            feature=TrailDropsCfg(
                length=(5.5, 6.0), spacing=(0.0, 4.0), amplitude=Curriculum(0.0, (-0.5, -1.0)), count=2
            ),
            decorations=_TALL_CLEARANCE,
        ),
        "big_waves": TrailTerrainCfg(
            proportion=1.5,
            width=Curriculum(2.0, (1.2, 2.0)),
            feature=TrailWavesCfg(length=(3.0, 3.5), spacing=(0.0, 0.4), height=Curriculum(0.0, (0.3, 0.6))),
            roll={"sine": TrailSineRollCfg(amplitude=Curriculum(0.0, (0.0, 0.1)), period=_SWAY["sine"].period)},
        ),
        "little_waves": TrailTerrainCfg(
            proportion=0.6,
            width=Curriculum(2.0, (1.2, 2.0)),
            feature=TrailWavesCfg(length=(1.0, 1.5), spacing=(0.0, 0.2), height=Curriculum(0.0, (0.05, 0.2))),
            roll=_SWAY,
            deformations=_SMOOTH,
        ),
        "table_jumps": TrailTerrainCfg(
            proportion=0.6,
            width=Curriculum(2.0, (1.5, 2.0)),
            feature=TrailJumpsCfg(
                length=Curriculum((1.5, 2.0), (4.0, 5.0)),
                spacing=(1.0, 2.0),
                platform_spacing=(0.5, 2.0),
                height=Curriculum(0.0, (0.25, 0.55)),
                plateau=Curriculum(0.0, (0.35, 0.4)),
                gap=False,
                resolution=30,
            ),
        ),
        # curves
        "sine_cliff": TrailTerrainCfg(
            proportion=2.1,
            width=Curriculum(2.0, (0.5, 1.0)),
            feature=TrailSineCurvesCfg(
                length=Curriculum(12.0, (9.0, 12.0)), spacing=(0.0, 1.0), amplitude=Curriculum(0.0, (4.0, 6.0))
            ),
            walls=TrailWallsCfg(
                shapes={"rough": 1.0},
                directions={"up_down": 0.5, "up": 0.5},
                width=(0.7, 1.1),
                height=(0.4, 1.0),
                resolution=(5, 8),
            ),
        ),
        "sine_slalom": TrailTerrainCfg(
            proportion=1.4,
            width=Curriculum(2.0, (0.5, 0.7)),
            feature=TrailSineCurvesCfg(
                length=Curriculum(15.0, (5.0, 7.0)), spacing=(0.0, 3.0), amplitude=Curriculum(1.5, (2.0, 2.5))
            ),
        ),
        "wings_double": TrailTerrainCfg(
            proportion=1.05,
            width=Curriculum(2.0, (0.5, 1.5)),
            feature=TrailWingsCfg(
                length=10.0,
                spacing=(0.0, 2.0),
                platform_spacing=(1.0, 2.0),
                radius=Curriculum(1.0, (0.2, 0.4)),
                angle=Curriculum(0.0, (0.8, 0.9)),
                slope=Curriculum(0.0, (0.0, 0.5)),
                max_wing_length=(6.0, 7.0),
            ),
            deformations=_FLAT,
        ),
        "wings_single": TrailTerrainCfg(
            proportion=0.7,
            width=Curriculum(2.0, (0.5, 2.0)),
            feature=TrailWingsCfg(
                length=10.0,
                spacing=100.0,
                platform_spacing=(5.0, 8.0),
                radius=Curriculum(1.0, (0.1, 0.4)),
                angle=Curriculum(0.0, (0.9, 0.95)),
                slope=Curriculum(0.0, (0.0, 0.4)),
                max_wing_length=9.0,
            ),
        ),
        "wings_slalom": TrailTerrainCfg(
            proportion=1.75,
            width=Curriculum(2.0, (0.5, 0.7)),
            feature=TrailWingsCfg(
                length=Curriculum(15.0, (5.0, 6.0)),
                spacing=(0.0, 2.0),
                radius=Curriculum(2.0, 0.2),
                angle=Curriculum(0.0, (0.6, 0.7)),
                slope=Curriculum(0.0, (-0.15, 0.15)),
                max_wing_length=8.0,
            ),
        ),
        # skinnies and slalom
        "skinny": TrailTerrainCfg(
            proportion=2.0,
            width=Curriculum(2.5, (1.5, 2.5)),
            feature=TrailSkinnyCfg(
                length=Curriculum(2.0, (3.0, 7.0)),
                spacing=(3.0, 5.0),
                platform_spacing=(0.0, 1.0),
                beam_width=Curriculum(0.7, (0.4, 0.7)),
                beam_thickness=Curriculum(0.0, (0.1, 0.15)),
                amplitude_y=Curriculum(0.0, (0.0, 0.2)),
                amplitude_z=Curriculum(0.0, (0.0, 0.1)),
                knot=(0.25, 0.4),
            ),
        ),
        "slalom": TrailTerrainCfg(
            proportion=2.5,
            width=Curriculum(2.0, (1.1, 2.0)),
            feature=TrailSlalomCfg(
                length=Curriculum(0.4, (0.25, 0.4)),
                spacing=(1.0, 3.5),
                platform_spacing=(1.0, 3.0),
                height=Curriculum(1.0, (0.2, 1.0)),
                offset=Curriculum(1.0, (0.5, 1.0)),
            ),
            roll={"constant": TrailConstantRollCfg(angle=Curriculum(0.0, (0.0, 0.2)))},
        ),
    },
)
"""Mountain-bike trail terrains, weighted towards the features that are hardest to learn."""
