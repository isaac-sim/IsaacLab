# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Typed constructors for common MDP2 uses with explicit scene bindings. A joint selection is an entity, for all of
its joints, or a subset of its joints."""

from . import mdp
from .config import Entity, Event, Observation, Reward, SubsetSelector, Termination, Tunable, UniformNoise, terminated


def joint_pos_rel(
    selection: Entity | SubsetSelector, *, noise: UniformNoise | None = None, scale: float | None = None
) -> Observation:
    """Observe joint positions relative to their defaults.

    Args:
        selection: The joints to observe.
        noise: Noise added to the observation [rad or m].
        scale: Factor applied after the noise.
    """
    robot, joints = _joints(selection)
    return Observation(
        mdp.joint_pos_rel,
        inputs={"joint_pos": robot.joint_pos, "default_joint_pos": robot.default_joint_pos, "joint_ids": joints},
        noise=noise,
        scale=scale,
    )


def joint_vel_rel(
    selection: Entity | SubsetSelector, *, noise: UniformNoise | None = None, scale: float | None = None
) -> Observation:
    """Observe joint velocities relative to their defaults.

    Args:
        selection: The joints to observe.
        noise: Noise added to the observation [rad/s or m/s].
        scale: Factor applied after the noise.
    """
    robot, joints = _joints(selection)
    return Observation(
        mdp.joint_vel_rel,
        inputs={"joint_vel": robot.joint_vel, "default_joint_vel": robot.default_joint_vel, "joint_ids": joints},
        noise=noise,
        scale=scale,
    )


def is_alive(*, weight: float | Tunable = 1.0) -> Reward:
    """Reward worlds that have not terminated."""
    return Reward(mdp.is_alive, inputs={"terminated": terminated}, weight=weight)


def is_terminated(*, weight: float | Tunable = 1.0) -> Reward:
    """Reward termination."""
    return Reward(mdp.is_terminated, inputs={"terminated": terminated}, weight=weight)


def joint_pos_target_l2(selection: Entity | SubsetSelector, target: float, *, weight: float | Tunable = 1.0) -> Reward:
    """Reward squared distance from the target position.

    Args:
        selection: The joints to compare.
        target: Target position of every selected joint [rad or m].
        weight: Weight of the reward.
    """
    robot, joints = _joints(selection)
    return Reward(
        mdp.joint_pos_target_l2,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": joints},
        params={"target": target},
        weight=weight,
    )


def joint_vel_l1(selection: Entity | SubsetSelector, *, weight: float | Tunable = 1.0) -> Reward:
    """Reward absolute joint velocity.

    Args:
        selection: The joints to penalize.
        weight: Weight of the reward, negative for a penalty.
    """
    robot, joints = _joints(selection)
    return Reward(mdp.joint_vel_l1, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}, weight=weight)


def joint_pos_out_of_bounds(selection: Entity | SubsetSelector, bounds: tuple[float, float]) -> Termination:
    """Terminate when any selected joint leaves the bounds.

    Args:
        selection: The joints to check.
        bounds: Lower and upper joint position [rad or m].
    """
    robot, joints = _joints(selection)
    return Termination(
        mdp.joint_pos_out_of_bounds,
        inputs={"joint_pos": robot.joint_pos, "joint_ids": joints},
        params={"bounds": bounds},
    )


def reset_joints(
    selection: Entity | SubsetSelector, position_range: tuple[float, float], velocity_range: tuple[float, float]
) -> Event:
    """Reset the selected joints by uniform offsets from their default state, clamped to their soft limits.

    Args:
        selection: The joints to reset.
        position_range: Range of the position offset [rad or m].
        velocity_range: Range of the velocity offset [rad/s or m/s].
    """
    robot, joints = _joints(selection)
    return Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": joints,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": (position_range, velocity_range)},
    )


def _joints(selection: Entity | SubsetSelector) -> tuple[Entity, SubsetSelector]:
    joints = selection.joints(".*") if isinstance(selection, Entity) else selection
    if joints.dim != "joints":
        raise ValueError(f"Expected joints, got {joints}.")
    return Entity(joints.entity), joints
