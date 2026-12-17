# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared rigid starts and a single cup-local particle lattice for all reset rows."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import warp as wp
from isaaclab_experimental.mdp2 import Term, TermContext

from isaaclab_tasks.contrib.franka_pour.pour_env import (
    ARM_JOINTS,
    FINGER_JOINTS,
    GRASPING_CATEGORY,
    load_pour_states,
    pour_particle_layout,
)
from isaaclab_tasks.contrib.franka_pour.pour_env_cfg import FRANKA_POUR_RESET_DATASET_ASSET_ID


@dataclass
class FromPourDataset:
    """Validated starts for :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states`."""

    path: str = FRANKA_POUR_RESET_DATASET_ASSET_ID
    content_sha256: str | None = None
    contract: dict[str, object] | None = None

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if groups is not None or self.contract is None:
            raise ValueError("Franka pour needs shared reset states and a resolved scene contract.")
        states = load_pour_states(self.path, self.content_sha256, self.contract, ctx.rng.device)
        # The USD joint order can differ from the generator's arm-then-fingers order.
        robot = ctx.entity("joint_pos")
        ids, _ = robot.find_joints(ARM_JOINTS + FINGER_JOINTS, preserve_order=True)
        if len(ids) != robot.num_joints or len(ids) != 9:
            raise ValueError("The reset dataset requires the seven Panda arm and two finger joints.")
        order = torch.argsort(torch.as_tensor(ids, device=ctx.rng.device))

        def joints(arm: str, fingers: str) -> torch.Tensor:
            return torch.cat((states[arm], states[fingers]), dim=1)[:, order]

        difficulty = states["difficulty"]
        milestones = difficulty.new_tensor((0.20, 0.32, 0.50, 0.75, 0.95, 1.00))
        next_goal = torch.searchsorted(milestones, difficulty + 1.0e-6).clamp_max(len(milestones) - 1)
        grasping = states["category"] == GRASPING_CATEGORY
        return {
            "joint_pos": joints("arm_joint_position", "finger_joint_position"),
            "joint_vel": joints("arm_joint_velocity", "finger_joint_velocity"),
            "joint_pos_target": joints("arm_joint_position", "finger_joint_target"),
            "source_pose": states["source_root_pose"],
            "source_vel": states["source_root_velocity"],
            "target_pose": states["target_root_pose"],
            "target_vel": states["target_root_velocity"],
            "reset_info": torch.stack((milestones[next_goal], grasping.float()), dim=1),
        }


@wp.func
def _reset_info(world: int, command: wp.array2d(dtype=float)):
    # reset_to_states restores this command after command resampling.
    command[world, 0] = 1.0
    command[world, 1] = 0.0


reset_info = Term(warp=_reset_info, shape=("worlds", 2))


def _layout(ctx: TermContext) -> None:
    # The cup may already have moved when the task is rebuilt on a running scene.
    pose = ctx.entity("source_pose").data.default_root_pose.torch[0].clone()
    pose[:3] += ctx.scene_data.data("scene", "env_origins").torch[0]
    pos, vel = pour_particle_layout(ctx.entity("positions"), pose)
    ctx.cache["position"] = wp.from_torch(pos.contiguous(), dtype=wp.vec3f)
    ctx.cache["velocity"] = wp.from_torch(vel.contiguous(), dtype=wp.vec3f)


@wp.kernel
def _fill(
    mask: wp.array(dtype=wp.bool),
    source_pose: wp.array(dtype=wp.transformf),
    position: wp.array(dtype=wp.vec3f),
    velocity: wp.array(dtype=wp.vec3f),
    positions: wp.array2d(dtype=wp.vec3f),
    velocities: wp.array2d(dtype=wp.vec3f),
):
    world, particle = wp.tid()
    if mask[world]:
        positions[world, particle] = wp.transform_point(source_pose[world], position[particle])
        velocities[world, particle] = wp.transform_vector(source_pose[world], velocity[particle])


def _refill(mask, source_pose, positions, velocities, cache):
    wp.launch(
        _fill,
        positions.shape,
        inputs=[mask, source_pose, cache["position"], cache["velocity"]],
        outputs=[positions, velocities],
        device=positions.device,
    )


refill = Term(warp=_refill, init=_layout)
