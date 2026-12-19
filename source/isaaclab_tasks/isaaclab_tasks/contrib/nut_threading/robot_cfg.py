# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flexiv Rizon 4s + Sharpa Wave articulation configuration, joint groups, and pad contact anchors."""

from __future__ import annotations

import math

from isaaclab_newton.sim.schemas import MujocoJointCfg, NewtonArticulationCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from isaaclab_assets import FLEXIV_RIZON4S_SHARPA_WAVE_CFG

ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{k}" for k in range(1, 8))
THUMB_JOINT_NAMES: tuple[str, ...] = (
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
)
INDEX_JOINT_NAMES: tuple[str, ...] = (
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
)
ACTIVE_JOINT_NAMES: tuple[str, ...] = ARM_JOINT_NAMES + THUMB_JOINT_NAMES + INDEX_JOINT_NAMES

# Middle, ring, and pinky fingers folded tightly into the palm to stay clear of the bolt, nut, and table.
CURLED_FINGERS_RAD: dict[str, float] = {
    "right_pinky_CMC": 0.0,
    **{
        f"right_{f}_{j}": math.radians(deg)
        for f in ("middle", "ring", "pinky")
        for j, deg in (("MCP_FE", 70.0), ("MCP_AA", 0.0), ("PIP", 80.0), ("DIP", 60.0))
    },
}

# Fingertip pad contact points in each elastomer body frame [m], high on the rounded palmar tip curve.
FINGERTIP_PAD_CONTACT_POINTS_M: dict[str, tuple[float, float, float]] = {
    "thumb": (0.0, -0.026522, -0.001031),
    "index": (0.0, -0.024598, -0.002202),
}


def make_robot_cfg() -> ArticulationCfg:
    """Build the Flexiv Rizon 4s + Sharpa Wave articulation config (USD path resolved at env startup)."""
    init_joints = {
        **{f"joint{i + 1}": math.radians(d) for i, d in enumerate((6.0, -55.0, 8.0, 125.0, 10.0, 200.0, 135.0))},
        **dict(
            zip(
                ACTIVE_JOINT_NAMES[7:],
                (0.528, 0.300, 0.161, -0.34, 0.022, 0.626, -0.34, 0.451, 0.302),
            )
        ),
        **CURLED_FINGERS_RAD,
    }
    hand_keys = (
        "right_thumb_CMC_(FE|AA)",
        "right_(thumb|index|middle|ring|pinky)_MCP_(FE|AA)",
        "right_thumb_IP",
        "right_(index|middle|ring|pinky)_PIP",
        "right_(index|middle|ring|pinky)_DIP",
        "right_pinky_CMC",
    )

    def _hand(vals: tuple[float, ...]) -> dict[str, float]:
        return dict(zip(hand_keys, vals))

    return FLEXIV_RIZON4S_SHARPA_WAVE_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=FLEXIV_RIZON4S_SHARPA_WAVE_CFG.spawn.replace(
            usd_path="",
            articulation_props=NewtonArticulationCfg(self_collision_enabled=True),
            joint_drive_props={"/Physics/.*": [MujocoJointCfg(actuatorgravcomp=True)]},
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joints),
        actuators={
            "rizon4s_arm": ImplicitActuatorCfg(
                joint_names_expr=["joint(1|2|3|4|5|6|7)"],
                joint_effort_limit={"joint(1|2)": 100.0, "joint(3|4)": 60.0, "joint(5|6|7)": 20.0},
                joint_velocity_limit=3.14,
                stiffness={"joint(1|2|3|4)": 300.0, "joint(5|6|7)": 100.0},
                damping={"joint(1|2|3|4)": 30.0, "joint(5|6|7)": 10.0},
                armature=0.1,
                friction=0.0,
            ),
            "sharpa_hand": ImplicitActuatorCfg(
                joint_names_expr=["right_.*"],
                joint_effort_limit=_hand((3.0, 2.0, 0.6, 0.6, 0.2, 0.5)),
                joint_velocity_limit=15.0,
                stiffness=_hand((50.0, 40.0, 15.0, 15.0, 5.0, 5.0)),
                damping=_hand((1.0, 0.8, 0.3, 0.3, 0.1, 0.1)),
                armature=_hand((0.005, 0.003, 0.001, 0.001, 0.0005, 0.0005)),
                friction=_hand((0.1, 0.1, 0.05, 0.05, 0.01, 0.01)),
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )
