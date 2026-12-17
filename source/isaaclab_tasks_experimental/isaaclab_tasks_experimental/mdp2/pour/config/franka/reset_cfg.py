# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared starts from generator tasks or an MDP2 reset file."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.paths import ISAACLAB_ROOT

from ... import reset
from ...geometry import SOURCE_CUP_GEOMETRY
from ...scene import ARM_JOINT_NAMES, FINGER_JOINT_NAMES, GRIPPER_OPEN_POSITION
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


@dataclass
class PourStarts:
    """Generate a shared bank once, or use a saved bank from the same Panda scene."""

    num_states: int = 2048
    table_only: bool = False
    path: str | None = None
    sha256: str | None = None

    def __call__(self, ctx: mdp2.TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if groups is not None:
            raise ValueError("Pour starts must be shared across worlds.")
        if tuple(ctx.entity("joint_pos").joint_names) != ARM_JOINT_NAMES + FINGER_JOINT_NAMES:
            raise ValueError("Pour starts require the Panda arm joints in order, followed by the two fingers.")
        if self.path is not None:
            return self._load(ctx, ISAACLAB_ROOT / Path(self.path).expanduser())
        if self.sha256 is not None:
            raise ValueError("A reset file path is required with sha256.")
        if self.table_only:
            return mdp.FromTask(STAGES["reach"], num_states=32)(ctx, groups)
        if self.num_states < len(STAGES):
            raise ValueError(f"Pouring needs at least {len(STAGES)} reset states to cover all stages.")
        count, extra = divmod(self.num_states, len(STAGES))
        return mdp.FromSources(
            [
                mdp.FromTask(task, num_states=count + int(i < extra), max_rolls=20000)
                for i, task in enumerate(STAGES.values())
            ]
        )(ctx, groups)

    def _load(self, ctx: mdp2.TermContext, path: Path) -> dict[str, torch.Tensor]:
        """Check a native file against the live Panda outputs before uploading it to the reset buffers."""
        if self.sha256 is not None:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                    raise ValueError("The reset file SHA-256 does not match.")
        states = mdp.FromFile(path)(ctx, None)
        for key, output in ctx.outputs.items():
            value = states.get(key)
            if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[1:] != output.shape[1:]:
                raise ValueError(f"Expected reset field {key} with trailing shape {output.shape[1:]}.")
            if value.dtype != output.dtype or value.shape[0] == 0 or not torch.isfinite(value).all():
                raise ValueError(f"Expected finite, nonempty {output.dtype} reset field {key}.")
        for name in ("source_pose", "target_pose"):
            norm = torch.linalg.vector_norm(states[name][:, 3:], dim=1)
            if not torch.allclose(norm, torch.ones_like(norm), atol=1e-4):
                raise ValueError(f"Expected unit quaternions for {name}.")
        limits = ctx.entity("joint_pos").data.joint_pos_limits.torch[0]
        if not ((states["joint_pos"] >= limits[:, 0]) & (states["joint_pos"] <= limits[:, 1])).all():
            raise ValueError("Reset positions exceed the Panda joint limits.")
        return states
