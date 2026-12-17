# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""MicroDuck servo, IMU, command and gait terms for MDP2."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import warp as wp
from isaaclab_experimental.mdp2.config import Entity
from isaaclab_experimental.mdp2.rng import uniform

from isaaclab.utils import math as math_utils

from isaaclab_assets.robots.microduck import MICRODUCK_HEAD_JOINT_NAMES, MICRODUCK_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab_experimental.mdp2.eager import TermContext

    from isaaclab.assets import Articulation

from . import STEPS_PER_ROLLOUT

FOOT_TARGET_HEIGHT = 0.0425
FALL_THRESHOLD = -math.cos(math.radians(70.0))
HEAD = slice(
    MICRODUCK_JOINT_NAMES.index(MICRODUCK_HEAD_JOINT_NAMES[0]),
    MICRODUCK_JOINT_NAMES.index(MICRODUCK_HEAD_JOINT_NAMES[-1]) + 1,
)


def servos(ctx: TermContext) -> None:
    """Cache the joint indices in the deployed policy's order."""
    indices, _ = ctx.entity("robot").find_joints(MICRODUCK_JOINT_NAMES, preserve_order=True)
    ctx.cache["ids"] = torch.as_tensor(indices, device=ctx.scene_data.scene.device)


def calibrate(mask: torch.Tensor, bias: torch.Tensor) -> None:
    """Sample a fixed encoder bias in radians for each world and servo at startup."""
    bias.uniform_(-0.015, 0.015)


def apply(
    mask: torch.Tensor,
    action: torch.Tensor,
    cache: dict[str, Any],
    robot: Articulation,
    target: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    """Write 14 relative commands into absolute joint targets in radians, compensating for encoder bias."""
    ids = cache["ids"]
    target[:, ids] = robot.data.default_joint_pos.torch[:, ids] + action - bias


def encoders(robot: Articulation, cache: dict[str, Any], bias: torch.Tensor | None = None) -> torch.Tensor:
    """Return relative positions in policy order, optionally adding the encoder bias in radians."""
    ids = cache["ids"]
    pos = robot.data.joint_pos.torch[:, ids] - robot.data.default_joint_pos.torch[:, ids]
    return pos if bias is None else pos + bias


def velocity(robot: Articulation, cache: dict[str, Any]) -> torch.Tensor:
    """Return relative joint velocities in policy order in rad/s."""
    ids = cache["ids"]
    return robot.data.joint_vel.torch[:, ids] - robot.data.default_joint_vel.torch[:, ids]


def delayed_velocity(
    previous: torch.Tensor, robot: Articulation, cache: dict[str, Any], age: torch.Tensor
) -> torch.Tensor:
    """Read the previous joint velocities, using current values on the first step after reset."""
    return torch.where((age == 0)[:, None], velocity(robot, cache), previous)


def remember_velocity(previous: torch.Tensor, robot: Articulation, cache: dict[str, Any]) -> None:
    """Store joint velocities for the next observation."""
    previous.copy_(velocity(robot, cache))


def mount(ctx: TermContext, noise: bool) -> None:
    """Sample a fixed IMU mounting rotation of up to six degrees per world."""
    axis = torch.nn.functional.normalize(torch.randn(ctx.num_worlds, 3, device=ctx.state["mounting"].device), dim=-1)
    angle = torch.rand(ctx.num_worlds, device=axis.device) * math.radians(6.0)
    ctx.state["mounting"].copy_(math_utils.quat_from_angle_axis(angle, axis))


def reset_imu(
    mask: torch.Tensor, phase: torch.Tensor, lag: torch.Tensor, previous: torch.Tensor, rng: torch.Tensor
) -> None:
    """Clear the lag buffers and stagger the two IMU sampling clocks for reset worlds."""
    phase.copy_(torch.where(mask[:, None], uniform(rng, 0, 64, (2,)).floor(), phase))
    lag.masked_fill_(mask[:, None], 0)
    previous.masked_fill_(mask[:, None, None], 0)


def reading(robot: Articulation, mounting: torch.Tensor) -> torch.Tensor:
    """Rotate body angular velocity and projected gravity into the mounted IMU frame."""
    vectors = torch.stack((robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch), dim=1)
    return math_utils.quat_apply(mounting[:, None, :].expand(-1, 2, -1), vectors)


def imu(
    robot: Articulation,
    mounting: torch.Tensor,
    previous: torch.Tensor,
    lag: torch.Tensor,
    age: torch.Tensor,
    rng: torch.Tensor,
    noise: bool,
) -> torch.Tensor:
    """Return delayed IMU angular rates (rad/s) followed by unit gravity, with optional training noise."""
    delayed = (lag.bool() & (age[:, None] > 0)).unsqueeze(-1)
    signal = torch.where(delayed, previous, reading(robot, mounting)).flatten(1)
    if not noise:
        return signal
    jitter = uniform(rng, -0.01, 0.01, (6,))
    jitter[:, :3] *= 3
    return signal + jitter


def update_imu(
    robot: Articulation,
    mounting: torch.Tensor,
    previous: torch.Tensor,
    phase: torch.Tensor,
    lag: torch.Tensor,
    age: torch.Tensor,
    rng: torch.Tensor,
) -> None:
    """Save both IMU vectors and resample their independent one-step delays every 64 control steps."""
    previous.copy_(reading(robot, mounting))
    due = (age[:, None] + phase) % 64 == 0
    lag.copy_(torch.where(due, uniform(rng, 0, 2, (2,), offset=6).floor(), lag))


def schedule(steps: torch.Tensor, initial: float, stages: tuple[tuple[int, float], ...]) -> torch.Tensor:
    """Return the per-world curriculum value at the given control step."""
    value = torch.full_like(steps, initial, dtype=torch.float32)
    for iteration, target in stages:
        value = torch.where(steps >= iteration * STEPS_PER_ROLLOUT, target, value)
    return value


def sample_velocity(command: torch.Tensor, mask: torch.Tensor, steps: torch.Tensor, rng: torch.Tensor) -> None:
    """Resample masked heading-frame planar commands (m/s) and world yaw rates (rad/s)."""
    draw = uniform(rng, 0, 1, (7,))
    x, y, yaw = (2 * draw[:, :3] - 1).unbind(1)
    forward = draw[:, 3] < 0.2
    x = torch.where(forward, (0.4 * x).abs().clamp(min=0.3), 0.4 * x)
    sample = torch.stack((x, torch.where(forward, 0.0, 0.3 * y), torch.where(forward, 0.0, yaw)), 1)
    standing = schedule(steps, 0.02, ((500, 0.05), (750, 0.1), (1000, 0.15), (1500, 0.2), (2000, 0.25)))
    turn = draw[:, 5] < 0.15
    sample.masked_fill_(((draw[:, 4] < standing) | turn)[:, None], 0)
    spin = 2 * draw[:, 6] - 1
    sample[:, 2] = torch.where(turn, spin.sign() * (0.4 + 0.6 * spin.abs()), sample[:, 2])
    command.copy_(torch.where(mask[:, None], sample, command))


def head_bounds(ctx: TermContext) -> None:
    """Cache the five stages of head joint command limits in radians."""
    ctx.cache["bounds"] = torch.tensor(
        [
            [0.05, 0.05, 0.07, 0.015],
            [0.17, 0.17, 0.21, 0.047],
            [0.39, 0.39, 0.49, 0.11],
            [0.72, 0.72, 0.91, 0.2],
            [1.1, 1.1, 1.4, 0.31],
        ],
        device=ctx.scene_data.scene.device,
    )


def sample_head(
    command: torch.Tensor, mask: torch.Tensor, steps: torch.Tensor, rng: torch.Tensor, cache: dict[str, Any]
) -> None:
    """Resample four head angles within the current curriculum bounds."""
    stage = (steps // (500 * STEPS_PER_ROLLOUT)).clamp(max=4)
    command.copy_(torch.where(mask[:, None], uniform(rng, -1, 1, (4,)) * cache["bounds"][stage], command))


def sample_body(command: torch.Tensor, mask: torch.Tensor, rng: torch.Tensor) -> None:
    """Resample body translations (m) and rotations (rad) for selected worlds."""
    sample = uniform(rng, -0.05, 0.05, (6,))
    sample[:, :3] *= 0.1
    command.copy_(torch.where(mask[:, None], sample, command))


def friction(mask: torch.Tensor, robot: Articulation, rng: torch.Tensor) -> None:
    """Randomize the BAM friction multiplier for reset worlds."""
    from isaaclab.actuators.newton import read_group_parameter, write_group_parameter  # noqa: PLC0415

    current = read_group_parameter(robot.actuators, "servos", "drive", "friction_scale")
    scales = torch.where(mask[:, None], uniform(rng, 0.9, 1.1, (1,)), current)
    write_group_parameter(robot.actuators, "servos", "drive", "friction_scale", scales)


def track_xy(command: torch.Tensor, robot: Articulation) -> torch.Tensor:
    """Reward heading-frame planar velocity tracking with a 0.15 m/s tolerance."""
    actual = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_link_lin_vel_w.torch
    )
    return torch.exp(-((command[:, :2] - actual[:, :2]) / 0.15).square().sum(1)).nan_to_num()


def track_yaw(command: torch.Tensor, robot: Articulation) -> torch.Tensor:
    """Reward world yaw-rate tracking with a 0.35 rad/s tolerance."""
    return torch.exp(-((command[:, 2] - robot.data.root_link_ang_vel_w.torch[:, 2]) / 0.35).square()).nan_to_num()


def speed(command: torch.Tensor) -> torch.Tensor:
    """Combine planar speed and absolute yaw rate for the standing test."""
    return command[:, :2].norm(dim=1) + command[:, 2].abs()


def pose_scales(ctx: TermContext) -> None:
    """Cache per-leg pose tolerances in radians for walking and standing."""
    ctx.cache["std"] = torch.tensor(
        [[0.3, 0.05, 0.4, 0.4, 0.25] * 2, [0.1, 0.05, 0.15, 0.15, 0.1] * 2], device=ctx.scene_data.scene.device
    )


def pose(command: torch.Tensor, position: torch.Tensor, cache: dict[str, Any]) -> torch.Tensor:
    """Regularize the legs around the nominal pose more tightly at rest than in motion."""
    leg = torch.cat((position[:, : HEAD.start], position[:, HEAD.stop :]), dim=1)
    std = cache["std"][(speed(command) < 0.01).long()]
    return torch.exp(-(leg / std).square().mean(1)).nan_to_num()


def head_bias(error: torch.Tensor, ema: torch.Tensor) -> torch.Tensor:
    """Update the signed tracking error average and penalize persistent head offsets."""
    ema.lerp_(error.nan_to_num(posinf=0.0, neginf=0.0), 0.02)
    return ema.abs().mean(1).nan_to_num(posinf=0.0)


def feet(ctx: TermContext) -> None:
    """Align articulation and contact fields in the policy's left-to-right ankle order."""
    selector = ctx.selectors["robot" if "robot" in ctx.selectors else "value"]
    entity = selector.name if isinstance(selector, Entity) else selector.entity
    names = ctx.scene_data.schema.entities[entity].names["bodies"]
    ctx.cache["ids"] = torch.tensor(
        [names.index("ankle_left"), names.index("ankle_right")], device=ctx.scene_data.scene.device
    )


def foot_height(value: torch.Tensor, origins: torch.Tensor, cache: dict[str, Any]) -> torch.Tensor:
    """Return ankle link heights above each environment origin in metres."""
    height = value[:, cache["ids"], 2] - origins[:, 2:3]
    return height.nan_to_num(posinf=0.0, neginf=0.0)


def foot_speed(robot: Articulation, cache: dict[str, Any]) -> torch.Tensor:
    """Return horizontal speeds at the ankle link origins in m/s."""
    velocity = robot.data.body_link_lin_vel_w.torch[:, cache["ids"], :2]
    return velocity.norm(dim=-1).nan_to_num(posinf=0.0)


def foot_sensor(value: torch.Tensor, cache: dict[str, Any]) -> torch.Tensor:
    """Gather the two ankles and zero invalid timing or force samples."""
    return value[:, cache["ids"]].nan_to_num(posinf=0.0, neginf=0.0)


def collision(force: torch.Tensor) -> torch.Tensor:
    """Count feet with a filtered self-contact force above 1 N."""
    return (force.norm(dim=-1) > 1.0).any(dim=-1).sum(dim=1).float()


def identity(value: torch.Tensor) -> torch.Tensor:
    """Forward a bound field unchanged as an observation."""
    return value


def head_error(pos: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Return the four signed head joint errors in radians."""
    return pos[:, HEAD] - goal


def moving(command: torch.Tensor) -> torch.Tensor:
    """Flag worlds commanded to translate or turn."""
    return (speed(command) > 0.01).float()


def action_penalty(steps: torch.Tensor) -> torch.Tensor:
    """Ramp the action-change penalty from 0.1 to 1 over the second half of training."""
    iteration = steps / STEPS_PER_ROLLOUT
    return 0.1 + 0.9 * ((iteration - 1500) / 2000).clamp(0, 1)


def bias_penalty(steps: torch.Tensor) -> torch.Tensor:
    """Increase the penalty for persistent head error as the command range expands."""
    return schedule(steps, 0.0, ((600, 1.0), (1000, 2.0), (1500, 3.0)))


def base_lin_vel(robot: Articulation) -> torch.Tensor:
    """Return body-frame linear velocity in m/s."""
    return robot.data.root_lin_vel_b.torch


def base_ang_vel(robot: Articulation) -> torch.Tensor:
    """Return body-frame angular velocity in rad/s."""
    return robot.data.root_ang_vel_b.torch


def projected_gravity(robot: Articulation) -> torch.Tensor:
    """Return the unit gravity vector in the body frame."""
    return robot.data.projected_gravity_b.torch


def foot_contact(forces: torch.Tensor) -> torch.Tensor:
    """Flag each foot with nonzero net contact force."""
    return (forces.norm(dim=-1) > 0).float()


def foot_contact_forces(forces: torch.Tensor) -> torch.Tensor:
    """Flatten signed, log-compressed contact forces in left-to-right order."""
    return (forces.sign() * forces.abs().log1p()).flatten(1)


def upright(robot: Articulation) -> torch.Tensor:
    """Reward alignment of the trunk with gravity."""
    return torch.exp(-robot.data.projected_gravity_b.torch[:, :2].square().sum(1) / 0.05).nan_to_num()


def body_ang_vel(robot: Articulation) -> torch.Tensor:
    """Penalize local roll and pitch rates, including during tilted turns."""
    return robot.data.root_ang_vel_b.torch[:, :2].square().sum(1).nan_to_num(posinf=0.0)


def dof_pos_limits(pos: torch.Tensor, limits: torch.Tensor) -> torch.Tensor:
    """Sum joint excursions outside soft limits in radians."""
    lower, upper = limits.unbind(-1)
    return ((lower - pos).relu() + (pos - upper).relu()).sum(dim=1).nan_to_num(posinf=0.0)


def supported_swing(air: torch.Tensor, contact: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """Reward a swing only while the opposite foot has sustained ground contact."""
    return ((air > 0.125) & (air < 0.3) & (contact.flip(1) > 0.125)).any(1).float() * moving


def air_time(air: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """Count moving feet in the desired 125–300 ms swing interval."""
    return ((air > 0.125) & (air < 0.3)).float().sum(1) * moving


def foot_clearance(height: torch.Tensor, speed: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """Weight absolute clearance error by horizontal ankle speed during motion."""
    return (((height - FOOT_TARGET_HEIGHT).abs() * speed).sum(1) * moving).nan_to_num(posinf=0.0)


def foot_slip(speed: torch.Tensor, contact: torch.Tensor, moving: torch.Tensor) -> torch.Tensor:
    """Penalize squared horizontal speed of planted feet during motion."""
    return ((speed.square() * (contact > 0)).sum(1) * moving).nan_to_num(posinf=0.0)


def head_pose_tracking(error: torch.Tensor) -> torch.Tensor:
    """Reward head tracking within a 0.5 rad tolerance."""
    return torch.exp(-(error / 0.5).square()).mean(1).nan_to_num()


def fell_over(robot: Articulation) -> torch.Tensor:
    """Terminate worlds tilted more than 70 degrees from upright."""
    return robot.data.projected_gravity_b.torch[:, 2] > FALL_THRESHOLD


def nan_state(
    pos: torch.Tensor, vel: torch.Tensor, pose: torch.Tensor, twist: torch.Tensor, forces: torch.Tensor
) -> torch.Tensor:
    """Terminate worlds with non-finite joint, root or contact data."""
    valid = torch.isfinite(pos).all(1) & torch.isfinite(vel).all(1)
    valid &= torch.isfinite(pose).all(1) & torch.isfinite(twist).all(1)
    return ~(valid & torch.isfinite(forces).flatten(1).all(1))


def init_com(ctx: TermContext, max_offset: float) -> None:
    """Cache the body selection and store its startup COM poses for subsequent resets."""
    asset = ctx.entity("asset")
    ids = ctx.inputs["body_ids"].long()
    ctx.cache["ids"] = ids
    ctx.cache["body_mask"] = wp.from_torch(
        torch.zeros(asset.num_bodies, device=ids.device, dtype=torch.bool).index_fill_(0, ids, True)
    )
    ctx.state["com"].copy_(asset.data.body_com_pose_b.torch[:, ids])


def randomize_com(
    mask: torch.Tensor,
    rng: torch.Tensor,
    asset: Articulation,
    body_ids: torch.Tensor,
    com: torch.Tensor,
    steps: torch.Tensor,
    cache: dict[str, Any],
    max_offset: float,
) -> None:
    """Widen the reset distribution while retaining each link's startup pose."""
    radius = schedule(steps, 0.003, ((500, 0.005), (1000, 0.01), (1500, max_offset)))
    offset = uniform(rng, -1.0, 1.0, (3,)) * radius[:, None]
    poses = asset.data.body_com_pose_b.torch.clone()
    poses[:, cache["ids"]] = com
    poses[:, cache["ids"], :3] += offset[:, None]
    asset.set_coms_mask(coms=poses, body_mask=cache["body_mask"], env_mask=wp.from_torch(mask))
