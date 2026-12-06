# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the tabletop task: the hand's distance to a point above an object, and the object's position."""

import torch
import warp as wp
from isaaclab_experimental.mdp2 import Term

from isaaclab.utils import math as math_utils


@wp.func
def _hover_error(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    object_pose_w: wp.array(dtype=wp.transformf),
    height: float,
) -> float:
    hand = wp.transform_get_translation(body_link_pose_w[world, body_ids[0]])
    goal = wp.transform_get_translation(object_pose_w[world]) + wp.vec3f(0.0, 0.0, height)
    return wp.length(hand - goal)


def _hover_error_torch(body_link_pose_w, body_ids, object_pose_w, height):
    goal = object_pose_w[:, :3] + torch.tensor([0.0, 0.0, height], device=object_pose_w.device)
    return torch.linalg.norm(body_link_pose_w[:, body_ids[0], :3] - goal, dim=-1)


hover_error = Term(torch=_hover_error_torch, warp=_hover_error)
"""Distance [m] from the first ``body_ids`` body to the point ``height`` above the object's origin."""


@wp.func
def _object_position_b(
    world: int, i: int, root_link_pose_w: wp.array(dtype=wp.transformf), object_pose_w: wp.array(dtype=wp.transformf)
) -> float:
    position = wp.transform_get_translation(object_pose_w[world])
    return wp.transform_point(wp.transform_inverse(root_link_pose_w[world]), position)[i]


def _object_position_b_torch(root_link_pose_w, object_pose_w):
    position, _ = math_utils.subtract_frame_transforms(
        root_link_pose_w[:, :3], root_link_pose_w[:, 3:7], object_pose_w[:, :3]
    )
    return position


object_position_b = Term(torch=_object_position_b_torch, warp=_object_position_b, shape=("worlds", 3))
"""The object's position in the robot's root frame [m]."""


@wp.func
def _below(world: int, value: wp.array(dtype=float), threshold: float) -> float:
    return wp.where(value[world] < threshold, 1.0, 0.0)


below = Term(torch=lambda value, threshold: (value < threshold).float(), warp=_below)
"""1 where ``value`` is below ``threshold``, else 0."""
