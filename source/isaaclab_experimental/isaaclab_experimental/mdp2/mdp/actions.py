# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms, the MDP2 counterparts of the action terms of :mod:`isaaclab.envs.mdp.actions`.

An action term gets its columns of the action as ``action`` and writes its ``outputs``. Actions that only scale and
offset the action into a field are :class:`~isaaclab_experimental.mdp2.DirectAction` s, which need no term.
"""

from __future__ import annotations

import torch
import warp as wp

from ..config import Action, Entity, SubsetSelector, typed_term


@wp.func
def _binary_joint_position(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    open_position: float,
    close_position: float,
    threshold: float,
    close_above: bool,
):
    target = open_position
    if (action[world, 0] > threshold) == close_above:
        target = close_position
    for joint in range(joint_ids.shape[0]):
        joint_pos_target[world, joint_ids[joint]] = target


def _binary_joint_position_torch(
    action: torch.Tensor,
    joint_pos_target: torch.Tensor,
    joint_ids: torch.Tensor,
    open_position: float,
    close_position: float,
    threshold: float,
    close_above: bool,
    mask: torch.Tensor | None,
) -> None:
    close = (action[:, :1] > threshold) == close_above
    target = torch.where(close, close_position, open_position).expand(-1, len(joint_ids))
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, joint_ids])
    joint_pos_target[:, joint_ids] = target


@typed_term(
    torch=_binary_joint_position_torch, warp=_binary_joint_position, shape=("worlds", 1), outputs=("joint_pos_target",)
)
def binary_joint_position(
    joints: Entity | SubsetSelector, open_position: float, close_position: float, threshold: float, close_above: bool
) -> Action:
    """Open or close a gripper by which side of a threshold the action is on.

    MDP1's ``BinaryJointPositionAction`` closes below zero, ``threshold=0.0, close_above=False``, which here also closes
    at zero. Its ``AbsBinaryJointPositionAction`` opens above 0.5 by default, ``threshold=0.5, close_above=False``.

    Args:
        joints: The gripper's joints, whose position targets to write.
        open_position: Target [m or rad, depending on joint type] of the open gripper.
        close_position: Target [m or rad, depending on joint type] of the closed gripper.
        threshold: Action value that separates open from closed.
        close_above: Whether actions above the threshold close the gripper, rather than those at or below it.
    """
