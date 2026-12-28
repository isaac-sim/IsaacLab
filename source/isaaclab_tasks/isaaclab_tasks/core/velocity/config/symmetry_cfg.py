# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Symmetry data augmentation of the velocity-tracking agents, shared by each robot's agents."""

from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

XYZ = ("x", "y", "z")
ANGULAR = ("angular_x", "angular_y", "angular_z")
LEFT_RIGHT = {"left_(.*)": r"right_\1", "right_(.*)": r"left_\1"}

VELOCITY_OBSERVATIONS = {
    "base_lin_vel": XYZ,
    "base_ang_vel": ANGULAR,
    "projected_gravity": XYZ,
    "velocity_commands": ("x", "y", "angular_z"),
    "joint_pos": ("joints",),
    "joint_vel": ("joints",),
    "actions": ("last_action",),
    "height_scan": ("rays",),
}
"""Data patterns of the velocity observation terms."""

VELOCITY_ACTIONS = {"joint_pos": ("joints",)}
"""Data pattern of the velocity joint-position action."""

ANYMAL_SYMMETRY_CFG = RslRlSymmetryCfg(
    use_data_augmentation=True,
    reflections={"y": {"L(.*)": r"R\1", "R(.*)": r"L\1"}, "x": {"(.)F(.*)": r"\1H\2", "(.)H(.*)": r"\1F\2"}},
    observations=VELOCITY_OBSERVATIONS,
    actions=VELOCITY_ACTIONS,
)
"""Left/right, front/back, and diagonal reflections of ANYmal, whose joints are ``<L|R><F|H>_<HAA|HFE|KFE>``."""

G1_SYMMETRY_CFG = RslRlSymmetryCfg(
    use_data_augmentation=True,
    reflections={"y": LEFT_RIGHT},
    observations=VELOCITY_OBSERVATIONS,
    actions=VELOCITY_ACTIONS,
)
"""Left/right reflection of the G1 assets, which preserves their default poses."""
