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
from isaaclab_newton.assets import MPMObject

from isaaclab.utils import math as math_utils

from .geometry import SOURCE_CUP_GEOMETRY
from .reset_dataset_io import reset_dataset_validate_runtime, resolve_reset_dataset_path
from .scene import ARM_JOINT_NAMES, FINGER_JOINT_NAMES, RESET_DATASET_PATH

_GRASPING_CATEGORY = 1


@dataclass
class FromPourDataset:
    """Validated starts for :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states`."""

    path: str = RESET_DATASET_PATH
    content_sha256: str | None = None
    contract: dict[str, object] | None = None

    def __call__(self, ctx: TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if groups is not None or self.contract is None:
            raise ValueError("Franka pour needs shared reset states and a resolved scene contract.")
        payload = torch.load(resolve_reset_dataset_path(self.path), map_location="cpu", weights_only=True)
        _, states, _ = reset_dataset_validate_runtime(
            payload, expected_content_sha256=self.content_sha256, expected_task_contract=self.contract
        )
        # The USD joint order can differ from the generator's arm-then-fingers order.
        robot = ctx.entity("joint_pos")
        ids, _ = robot.find_joints([*ARM_JOINT_NAMES, *FINGER_JOINT_NAMES], preserve_order=True)
        if len(ids) != robot.num_joints or len(ids) != 9:
            raise ValueError("The reset dataset requires the seven Panda arm and two finger joints.")
        order = torch.argsort(torch.as_tensor(ids))

        def joints(arm: str, fingers: str) -> torch.Tensor:
            return torch.cat((states[arm], states[fingers]), dim=1)[:, order]

        difficulty = states["difficulty"]
        milestones = difficulty.new_tensor((0.20, 0.32, 0.50, 0.75, 0.95, 1.00))
        next_goal = torch.searchsorted(milestones, difficulty + 1.0e-6).clamp_max(len(milestones) - 1)
        grasping = states["category"] == _GRASPING_CATEGORY
        rows = {
            "joint_pos": joints("arm_joint_position", "finger_joint_position"),
            "joint_vel": joints("arm_joint_velocity", "finger_joint_velocity"),
            "joint_pos_target": joints("arm_joint_position", "finger_joint_target"),
            "source_pose": states["source_root_pose"],
            "source_vel": states["source_root_velocity"],
            "target_pose": states["target_root_pose"],
            "target_vel": states["target_root_velocity"],
            "reset_info": torch.stack((milestones[next_goal], grasping.float()), dim=1),
        }
        return {name: value.to(ctx.rng.device, non_blocking=True) for name, value in rows.items()}


@wp.func
def _reset_info(world: int, command: wp.array2d(dtype=float)):
    # reset_to_states restores this command after command resampling.
    command[world, 0] = 1.0
    command[world, 1] = 0.0


reset_info = Term(warp=_reset_info, shape=("worlds", 2))


def particle_layout(media: MPMObject, source_pose_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the initial particle positions [m] and velocities [m/s] in the source frame."""
    default_state = media.data.default_particle_state_w
    if default_state is None:
        raise RuntimeError("Franka Pour media has no default particle state after physics initialization.")
    particle_state_w = default_state.torch[0]
    source_quat = source_pose_w[None, 3:7].expand(particle_state_w.shape[0], -1)
    pos = math_utils.quat_apply_inverse(
        source_quat,
        particle_state_w[:, :3] - source_pose_w[None, :3],
    )
    vel = math_utils.quat_apply_inverse(source_quat, particle_state_w[:, 3:])
    if not bool(torch.isfinite(pos).all() & torch.isfinite(vel).all()):
        raise RuntimeError("Franka Pour generated a non-finite source-cup particle layout.")
    source_lower = torch.as_tensor(SOURCE_CUP_GEOMETRY.inner_bounds[0], device=particle_state_w.device)
    source_upper = torch.as_tensor(SOURCE_CUP_GEOMETRY.inner_bounds[1], device=particle_state_w.device)
    if not bool(((pos >= source_lower) & (pos <= source_upper)).all()):
        raise RuntimeError("Franka Pour generated particles outside the source-cup cavity.")
    return pos, vel


def _layout(ctx: TermContext) -> None:
    # The cup may already have moved when the task is rebuilt on a running scene.
    pose = ctx.entity("source_pose").data.default_root_pose.torch[0].clone()
    pose[:3] += ctx.scene_data.data("scene", "env_origins").torch[0]
    pos, vel = particle_layout(ctx.entity("positions"), pose)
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
