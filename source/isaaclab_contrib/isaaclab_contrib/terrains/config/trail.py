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
_DECORATIONS = TrailDecorationsCfg()
_TALL_CLEARANCE = TrailDecorationsCfg(overhang_clearance=10.0)

TRAIL_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(48.0, 26.0),
    border_height=0.0,
    curriculum=True,
    num_rows=5,
    num_cols=17,
    sub_terrains={
        # roots and rocks
        "stones": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.5)),
            features={
                "stones": TrailStonesCfg(
                    length=Curriculum((0.2, 0.4), (0.2, 0.8)),
                    spacing=(0.0, 0.15),
                    height=Curriculum(0.01, (0.03, 0.08)),
                )
            },
            walls=_WALLS_UP,
            roll=_SWAY,
            deformations=_SMOOTH,
            platform_spacing=(5.0, 6.0),
            decorations=_DECORATIONS,
        ),
        "trunks": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.5)),
            features={
                "trunks": TrailRootsCfg(
                    length=(0.3, 0.5),
                    spacing=(2.0, 6.0),
                    height=Curriculum(0.01, (0.03, 0.2)),
                    amplitude_x=Curriculum(0.0, (0.0, 0.2)),
                    amplitude_z=Curriculum(0.0, (0.0, 0.02)),
                    period=(0.5, 2.0),
                )
            },
            walls=_WALLS_UP,
            roll=_SWAY,
            deformations=_SMOOTH,
            platform_spacing=(0.0, 2.0),
            decorations=_DECORATIONS,
        ),
        "roots": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.0)),
            features={
                "roots": TrailRootsCfg(
                    length=(0.18, 0.25),
                    spacing=(0.4, 3.0),
                    height=Curriculum(0.01, (0.03, 0.1)),
                    amplitude_x=Curriculum(0.0, (0.0, 0.2)),
                    amplitude_z=Curriculum(0.0, (0.0, 0.03)),
                    period=(0.3, 1.5),
                )
            },
            walls=_WALLS_UP,
            deformations=_SMOOTH,
            platform_spacing=(0.0, 2.0),
            decorations=_DECORATIONS,
        ),
        # drops
        "drops": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.5)),
            features={
                "drops": TrailDropsCfg(
                    length=Curriculum((5.5, 6.0), (4.5, 5.0)),
                    spacing=(4.0, 7.0),
                    amplitude=Curriculum(0.0, (1.0, 1.9)),
                )
            },
            decorations=_TALL_CLEARANCE,
            platform_spacing=(1.0, 5.0),
        ),
        "parallel_ramps": TrailTerrainCfg(
            width=Curriculum(2.0, (1.8, 2.5)),
            features={
                "parallel_ramps": TrailParallelRampsCfg(
                    length=Curriculum((1.0, 1.5), (2.0, 4.0)),
                    spacing=(4.0, 7.0),
                    height=Curriculum(0.0, (0.4, 0.7)),
                )
            },
            platform_spacing=(1.0, 5.0),
            decorations=_DECORATIONS,
        ),
        "ramps": TrailTerrainCfg(
            width=Curriculum(2.0, (1.0, 2.0)),
            features={
                "ramps": TrailRampsCfg(
                    length=Curriculum((1.0, 1.5), (2.5, 3.0)),
                    spacing=(4.0, 7.0),
                    height=Curriculum(0.0, (0.3, 0.7)),
                )
            },
            platform_spacing=(1.0, 6.0),
            decorations=_DECORATIONS,
        ),
        # waves
        "pits": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.5)),
            features={
                "pits": TrailDropsCfg(
                    length=(5.5, 6.0), spacing=(0.0, 4.0), amplitude=Curriculum(0.0, (-0.5, -1.0)), count=2
                )
            },
            decorations=_TALL_CLEARANCE,
        ),
        "big_waves": TrailTerrainCfg(
            width=Curriculum(2.0, (1.2, 2.0)),
            features={
                "big_waves": TrailWavesCfg(length=(3.0, 3.5), spacing=(0.0, 0.4), height=Curriculum(0.0, (0.3, 0.6)))
            },
            roll={"sine": TrailSineRollCfg(amplitude=Curriculum(0.0, (0.0, 0.1)), period=_SWAY["sine"].period)},
            decorations=_DECORATIONS,
        ),
        "little_waves": TrailTerrainCfg(
            width=Curriculum(2.0, (1.2, 2.0)),
            features={
                "little_waves": TrailWavesCfg(
                    length=(1.0, 1.5), spacing=(0.0, 0.2), height=Curriculum(0.0, (0.05, 0.2))
                )
            },
            roll=_SWAY,
            deformations=_SMOOTH,
            decorations=_DECORATIONS,
        ),
        "table_jumps": TrailTerrainCfg(
            width=Curriculum(2.0, (1.5, 2.0)),
            features={
                "table_jumps": TrailJumpsCfg(
                    length=Curriculum((1.5, 2.0), (4.0, 5.0)),
                    spacing=(1.0, 2.0),
                    height=Curriculum(0.0, (0.25, 0.55)),
                    plateau=Curriculum(0.0, (0.35, 0.4)),
                    gap=False,
                    resolution=30,
                )
            },
            platform_spacing=(0.5, 2.0),
            decorations=_DECORATIONS,
        ),
        # curves
        "sine_cliff": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.0)),
            features={
                "sine_cliff": TrailSineCurvesCfg(
                    length=Curriculum(12.0, (9.0, 12.0)), spacing=(0.0, 1.0), amplitude=Curriculum(0.0, (4.0, 6.0))
                )
            },
            walls=TrailWallsCfg(
                shapes={"rough": 1.0},
                directions={"up_down": 0.5, "up": 0.5},
                width=(0.7, 1.1),
                height=(0.4, 1.0),
                resolution=(5, 8),
            ),
            decorations=_DECORATIONS,
        ),
        "sine_slalom": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 0.7)),
            features={
                "sine_slalom": TrailSineCurvesCfg(
                    length=Curriculum(15.0, (5.0, 7.0)), spacing=(0.0, 3.0), amplitude=Curriculum(1.5, (2.0, 2.5))
                )
            },
            decorations=_DECORATIONS,
        ),
        "wings_double": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 1.5)),
            features={
                "wings_double": TrailWingsCfg(
                    length=10.0,
                    spacing=(0.0, 2.0),
                    radius=Curriculum(1.0, (0.2, 0.4)),
                    angle=Curriculum(0.0, (0.8, 0.9)),
                    slope=Curriculum(0.0, (0.0, 0.5)),
                    max_wing_length=(6.0, 7.0),
                )
            },
            deformations=_FLAT,
            platform_spacing=(1.0, 2.0),
            decorations=_DECORATIONS,
        ),
        "wings_single": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 2.0)),
            features={
                "wings_single": TrailWingsCfg(
                    length=10.0,
                    spacing=100.0,
                    radius=Curriculum(1.0, (0.1, 0.4)),
                    angle=Curriculum(0.0, (0.9, 0.95)),
                    slope=Curriculum(0.0, (0.0, 0.4)),
                    max_wing_length=9.0,
                )
            },
            platform_spacing=(5.0, 8.0),
            decorations=_DECORATIONS,
        ),
        "wings_slalom": TrailTerrainCfg(
            width=Curriculum(2.0, (0.5, 0.7)),
            features={
                "wings_slalom": TrailWingsCfg(
                    length=Curriculum(15.0, (5.0, 6.0)),
                    spacing=(0.0, 2.0),
                    radius=Curriculum(2.0, 0.2),
                    angle=Curriculum(0.0, (0.6, 0.7)),
                    slope=Curriculum(0.0, (-0.15, 0.15)),
                    max_wing_length=8.0,
                )
            },
            decorations=_DECORATIONS,
        ),
        # skinnies and slalom
        "skinny": TrailTerrainCfg(
            width=Curriculum(2.5, (1.5, 2.5)),
            features={
                "skinny": TrailSkinnyCfg(
                    length=Curriculum(2.0, (3.0, 7.0)),
                    spacing=(3.0, 5.0),
                    beam_width=Curriculum(0.7, (0.4, 0.7)),
                    beam_thickness=Curriculum(0.0, (0.1, 0.15)),
                    amplitude_y=Curriculum(0.0, (0.0, 0.2)),
                    amplitude_z=Curriculum(0.0, (0.0, 0.1)),
                    knot=(0.25, 0.4),
                )
            },
            platform_spacing=(0.0, 1.0),
            decorations=_DECORATIONS,
        ),
        "slalom": TrailTerrainCfg(
            width=Curriculum(2.0, (1.1, 2.0)),
            features={
                "slalom": TrailSlalomCfg(
                    length=Curriculum(0.8, (0.5, 0.8)),
                    radius=Curriculum(0.4, (0.25, 0.4)),
                    spacing=(1.0, 3.5),
                    height=Curriculum(1.0, (0.2, 1.0)),
                    offset=Curriculum(1.0, (0.5, 1.0)),
                )
            },
            roll={"constant": TrailConstantRollCfg(angle=Curriculum(0.0, (0.0, 0.2)))},
            platform_spacing=(1.0, 3.0),
            decorations=_DECORATIONS,
        ),
    },
)
"""Mountain-bike trail terrains: one column per preset, with the difficulty increasing along the rows."""
