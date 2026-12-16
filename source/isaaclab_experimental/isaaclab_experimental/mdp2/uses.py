# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Typed constructors for common MDP2 uses with explicit scene bindings."""

from . import mdp
from .config import Entity, Event, Observation, Reward, SubsetSelector, Termination, Tunable, UniformNoise, terminated


def _joints(selection: Entity | SubsetSelector) -> SubsetSelector:
    if isinstance(selection, Entity):
        return selection.joints(".*")
    if selection.dim != "joints":
        raise ValueError(f"Expected joints, got {selection}.")
    return selection


def joint_pos_rel(
    selection: Entity | SubsetSelector, *, noise: UniformNoise | None = None, scale: float | None = None
) -> Observation:
    """Observe joint positions relative to their defaults."""
    joints = _joints(selection)
    robot = Entity(joints.entity)
    return Observation(
        mdp.joint_pos_rel,
        inputs={"joint_pos": robot.joint_pos, "default_joint_pos": robot.default_joint_pos, "joint_ids": joints},
        noise=noise,
        scale=scale,
    )


def joint_vel_rel(
    selection: Entity | SubsetSelector, *, noise: UniformNoise | None = None, scale: float | None = None
) -> Observation:
    """Observe joint velocities relative to their defaults."""
    joints = _joints(selection)
    robot = Entity(joints.entity)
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


def joint_pos_target_l2(subset: SubsetSelector, target: float, *, weight: float | Tunable = 1.0) -> Reward:
    """Reward squared distance from the target position."""
    return Reward(
        mdp.joint_pos_target_l2,
        inputs={"joint_pos": Entity(subset.entity).joint_pos, "joint_ids": _joints(subset)},
        params={"target": target},
        weight=weight,
    )


def joint_vel_l1(subset: SubsetSelector, *, weight: float | Tunable = 1.0) -> Reward:
    """Reward absolute joint velocity."""
    return Reward(
        mdp.joint_vel_l1,
        inputs={"joint_vel": Entity(subset.entity).joint_vel, "joint_ids": _joints(subset)},
        weight=weight,
    )


def joint_pos_out_of_bounds(subset: SubsetSelector, bounds: tuple[float, float]) -> Termination:
    """Terminate when any selected joint leaves the bounds."""
    return Termination(
        mdp.joint_pos_out_of_bounds,
        inputs={"joint_pos": Entity(subset.entity).joint_pos, "joint_ids": _joints(subset)},
        params={"bounds": bounds},
    )


def reset_joints(
    subset: SubsetSelector, position_range: tuple[float, float], velocity_range: tuple[float, float]
) -> Event:
    """Reset the selected joints by offsets from their default state."""
    robot = Entity(subset.entity)
    return Event(
        mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": _joints(subset),
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
        params={"offset": (position_range, velocity_range)},
    )
