# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared starts from one generator task per stage."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from ... import reset
from ...geometry import SOURCE_CUP_GEOMETRY
from ...scene import GRIPPER_OPEN_POSITION
from .policy_cfg import GRIPPER_CLOSE_POSITION, HAND, robot, scene, source_cup, target_cup

JOINTS = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel, "joint_pos_target": robot.joint_pos_target}
CUPS = {
    "source_pose": source_cup.root_link_pose_w,
    "source_vel": source_cup.root_com_vel_w,
    "target_pose": target_cup.root_link_pose_w,
    "target_vel": target_cup.root_com_vel_w,
}
STATE = {**JOINTS, **CUPS, "reset_info": mdp2.commands.reset_info}


def _stage(
    goal: float,
    *,
    approach: tuple[float, float, float] | None = None,
    lift: tuple[float, float] = (0.0, 0.0),
    roll: tuple[float, float] = (0.0, 0.0),
    radius: tuple[float, float] = (0.16, 0.33),
    close: bool = False,
) -> mdp2.TaskCfg:
    """Propose an arm pose first, then place both cups from forward kinematics.

    The approach gives the minimum and maximum forward distance and lateral jitter [m]. Omit it to start
    grasping. Lift interpolates the table and raised arm poses. Roll is in degrees, receiver radius in meters.
    """
    held = approach is None
    width = SOURCE_CUP_GEOMETRY.outer_half_extents[1]
    opening = width if held else (width + 0.002 if close else GRIPPER_OPEN_POSITION)
    tool = {**HAND, "env_origins": scene.env_origins}
    return mdp2.TaskCfg(
        commands={"reset_info": mdp2.Command(reset.reset_info, params={"goal": goal, "held": held})},
        events={
            "arm": mdp2.Event(
                reset.arm,
                outputs=JOINTS,
                params={
                    "lift": lift,
                    "roll": roll,
                    "opening": opening,
                    "target": GRIPPER_CLOSE_POSITION if held or close else opening,
                },
            ),
            "cups": mdp2.Event(
                reset.cups,
                inputs=tool,
                outputs=CUPS,
                params={"held": held, "approach": approach or (0.0, 0.0, 0.0), "radius": radius},
            ),
        },
        terminations={
            "invalid": mdp2.Termination(
                reset.invalid,
                inputs={**tool, "source": CUPS["source_pose"], "target": CUPS["target_pose"]},
                params={"held": held},
            )
        },
    )


STAGES = {
    "reach": _stage(0.20, approach=(0.12, 0.26, 0.08), lift=(0.0, 0.60), roll=(-30.0, 30.0)),
    "approach": _stage(0.20, approach=(0.025, 0.10, 0.0)),
    "align": _stage(0.32, approach=(0.005, 0.025, 0.0)),
    "close": _stage(0.50, approach=(0.001, 0.010, 0.0), close=True),
    "lift": _stage(0.50, lift=(0.06, 0.32), roll=(-8.0, 8.0)),
    "carry": _stage(0.75, lift=(0.45, 0.95), roll=(-15.0, 15.0), radius=(0.06, 0.25)),
    "tip": _stage(0.95, lift=(0.85, 1.0), roll=(25.0, 115.0), radius=(0.02, 0.08)),
    "pour": _stage(1.00, lift=(0.90, 1.0), roll=(125.0, 160.0), radius=(0.0, 0.02)),
}


# Training shares 256 starts per stage. Playback starts from the table.
TRAINING_STARTS = mdp.FromSources([mdp.FromTask(task, num_states=256, max_rolls=20000) for task in STAGES.values()])
TABLE_STARTS = mdp.FromTask(STAGES["reach"], num_states=32)
