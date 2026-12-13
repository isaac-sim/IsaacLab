# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""MicroDuck servo, IMU, command and gait terms for MDP2."""

import math

import torch
import warp as wp
from isaaclab_experimental.mdp2.rng import uniform

from isaaclab.actuators.newton import write_group_parameter
from isaaclab.utils import math as math_utils

from isaaclab_assets.robots.microduck import MICRODUCK_JOINT_NAMES

MICRODUCK_STEPS_PER_ITERATION = 24


def bind(ctx, **params):
    ctx.cache["scene"] = ctx.scene_data


def servos(ctx):
    # The deployed order interleaves the head between the two legs.
    indices, _ = ctx.entity("robot").find_joints(MICRODUCK_JOINT_NAMES, preserve_order=True)
    ctx.cache["ids"] = torch.as_tensor(indices, device=ctx.scene_data.scene.device)


def calibrate(mask, bias):
    bias.uniform_(-0.015, 0.015)


def apply(mask, action, cache, robot, target, bias):
    ids = cache["ids"]
    target[:, ids] = robot.data.default_joint_pos.torch[:, ids] + action - bias


def encoders(robot, cache, bias=None):
    ids = cache["ids"]
    pos = robot.data.joint_pos.torch[:, ids] - robot.data.default_joint_pos.torch[:, ids]
    return pos if bias is None else pos + bias


def velocity(robot, cache):
    ids = cache["ids"]
    return robot.data.joint_vel.torch[:, ids] - robot.data.default_joint_vel.torch[:, ids]


def delayed_velocity(previous, robot, cache, age):
    return torch.where((age == 0)[:, None], velocity(robot, cache), previous)


def remember_velocity(previous, robot, cache):
    previous.copy_(velocity(robot, cache))


def mount(ctx):
    axis = torch.nn.functional.normalize(torch.randn(ctx.num_worlds, 3, device=ctx.state["mounting"].device), dim=-1)
    angle = torch.rand(ctx.num_worlds, device=axis.device) * math.radians(6.0)
    ctx.state["mounting"].copy_(math_utils.quat_from_angle_axis(angle, axis))


def reset_imu(mask, phase, lag, previous):
    phase[mask] = torch.randint_like(phase, 64)[mask]
    lag[mask] = 0
    previous[mask] = 0


def reading(robot, mounting):
    vectors = torch.stack((robot.data.root_ang_vel_b.torch, robot.data.projected_gravity_b.torch), dim=1)
    return math_utils.quat_apply(mounting[:, None, :].expand(-1, 2, -1), vectors)


def imu(robot, mounting, previous, lag, age, rng):
    delayed = (lag.bool() & (age[:, None] > 0)).unsqueeze(-1)
    signal = torch.where(delayed, previous, reading(robot, mounting)).flatten(1)
    noise = uniform(rng, -0.01, 0.01, (6,))
    noise[:, :3] *= 3
    return signal + noise


def update_imu(robot, mounting, previous, phase, lag, age):
    previous.copy_(reading(robot, mounting))
    due = (age[:, None] + phase) % 64 == 0
    lag.copy_(torch.where(due, torch.randint_like(lag, 2), lag))


def schedule(steps, initial, stages):
    value = torch.full_like(steps, initial, dtype=torch.float32)
    for iteration, target in stages:
        value = torch.where(steps >= iteration * MICRODUCK_STEPS_PER_ITERATION, target, value)
    return value


def sample_velocity(command, mask, steps):
    draw = torch.rand_like(command)
    sample = (2 * torch.rand_like(command) - 1) * command.new_tensor([0.4, 0.3, 1.0])
    forward = draw[:, 0] < 0.2
    sample[forward, 0] = sample[forward, 0].abs().clamp(min=0.3)
    sample[forward, 1:] = 0
    standing = schedule(steps, 0.02, ((500, 0.05), (750, 0.1), (1000, 0.15), (1500, 0.2), (2000, 0.25)))
    sample[draw[:, 1] < standing] = 0
    turn = draw[:, 2] < 0.15
    sample[turn, :2] = 0
    spin = 2 * torch.rand_like(command[:, 2]) - 1
    sample[turn, 2] = (spin.sign() * (0.4 + 0.6 * spin.abs()))[turn]
    command[mask] = sample[mask]


def sample_head(command, mask, steps):
    bounds = command.new_tensor(
        [
            [0.05, 0.05, 0.07, 0.015],
            [0.17, 0.17, 0.21, 0.047],
            [0.39, 0.39, 0.49, 0.11],
            [0.72, 0.72, 0.91, 0.2],
            [1.1, 1.1, 1.4, 0.31],
        ]
    )
    stage = (steps // (500 * MICRODUCK_STEPS_PER_ITERATION)).clamp(max=4)
    command[mask] = ((torch.rand_like(command) * 2 - 1) * bounds[stage])[mask]


def sample_body(command, mask):
    command[mask] = ((torch.rand_like(command) * 2 - 1) * command.new_tensor([0.005] * 3 + [0.05] * 3))[mask]


def friction(mask, cache):
    ids = mask.nonzero().flatten()
    if ids.numel():
        robot = cache["scene"].scene["robot"]
        scales = torch.empty(len(ids), 1, device=mask.device).uniform_(0.9, 1.1)
        write_group_parameter(
            robot.actuators,
            "servos",
            "drive",
            "friction_scale",
            values=scales.expand(-1, len(MICRODUCK_JOINT_NAMES)),
            env_ids=ids,
        )


def track_xy(command, robot):
    actual = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(robot.data.root_link_quat_w.torch), robot.data.root_link_lin_vel_w.torch
    )
    return torch.exp(-((command[:, :2] - actual[:, :2]) / 0.15).square().sum(1)).nan_to_num()


def track_yaw(command, robot):
    return torch.exp(-((command[:, 2] - robot.data.root_link_ang_vel_w.torch[:, 2]) / 0.35).square()).nan_to_num()


def speed(command):
    return command[:, :2].norm(dim=1) + command[:, 2].abs()


def pose(command, position):
    leg = torch.cat((position[:, :5], position[:, 9:]), dim=1)
    std = torch.where(
        (speed(command) < 0.01)[:, None],
        leg.new_tensor([0.1, 0.05, 0.15, 0.15, 0.1] * 2),
        leg.new_tensor([0.3, 0.05, 0.4, 0.4, 0.25] * 2),
    )
    return torch.exp(-(leg / std).square().mean(1)).nan_to_num()


def head_bias(error, ema):
    ema.lerp_(error.nan_to_num(), 0.02)
    return ema.abs().mean(1).nan_to_num()


def swing(height, contact, peak, moving):
    peak.copy_(torch.where(contact == 0, torch.maximum(peak, height), peak))
    landed = (contact > 0) & (contact <= 0.020001)
    cost = ((peak / 0.0425 - 1).square() * landed).sum(1)
    peak.masked_fill_(landed, 0.0)
    return cost * moving


def feet(ctx, **params):
    for name in ("robot", "contact_forces"):
        asset = ctx.scene_data.scene[name]
        ctx.cache[name] = torch.as_tensor(
            [asset.body_names.index(foot) for foot in ("ankle_left", "ankle_right")], device=ctx.scene_data.scene.device
        )
    bind(ctx)


def foot_height(cache):
    scene = cache["scene"].scene
    return (scene["robot"].data.body_link_pos_w.torch[:, cache["robot"], 2] - scene.env_origins[:, 2:3]).nan_to_num()


def foot_speed(cache):
    return cache["scene"].scene["robot"].data.body_link_lin_vel_w.torch[:, cache["robot"], :2].norm(dim=-1).nan_to_num()


def foot_sensor(cache, field):
    return getattr(cache["scene"].scene["contact_forces"].data, field).torch[:, cache["contact_forces"]].nan_to_num()


def collision(cache):
    force = cache["scene"].scene["self_collision"].data.force_matrix_w.torch
    return (force.norm(dim=-1) > 1.0).any(dim=-1).sum(dim=1).float()


def identity(value):
    return value


def head_error(pos, goal):
    return pos[:, 5:9] - goal


def moving(command):
    return (speed(command) > 0.01).float()


def action_penalty(steps):
    return schedule(steps, 0.1, ((3000, 0.2), (4000, 0.4), (5000, 0.6), (6000, 0.8), (7000, 1.0)))


def bias_penalty(steps):
    return schedule(steps, 0.0, ((600, 1.0), (1000, 2.0), (1500, 3.0)))


def base_lin_vel(robot):
    return robot.data.root_lin_vel_b.torch


def base_ang_vel(robot):
    return robot.data.root_ang_vel_b.torch


def projected_gravity(robot):
    return robot.data.projected_gravity_b.torch


def foot_contact(forces):
    return (forces.norm(dim=-1) > 0).float()


def foot_contact_forces(forces):
    return (forces.sign() * forces.abs().log1p()).flatten(1)


def upright(robot):
    return torch.exp(-robot.data.projected_gravity_b.torch[:, :2].square().sum(1) / 0.05).nan_to_num()


def body_ang_vel(robot):
    return robot.data.root_ang_vel_b.torch[:, :2].square().sum(1).nan_to_num()


def angular_momentum(cache):
    asset = cache["scene"].scene["robot"]
    mass = asset.data.body_mass.torch
    pos_w = asset.data.body_com_pos_w.torch
    lin_vel_w = asset.data.body_com_lin_vel_w.torch
    ang_vel_w = asset.data.body_com_ang_vel_w.torch
    quat_w = asset.data.body_com_quat_w.torch
    inertia_b = asset.data.body_inertia.torch.view(*mass.shape, 3, 3)
    total_mass = mass.sum(dim=1, keepdim=True).unsqueeze(-1)
    com_pos_w = (mass.unsqueeze(-1) * pos_w).sum(dim=1, keepdim=True) / total_mass
    com_lin_vel_w = (mass.unsqueeze(-1) * lin_vel_w).sum(dim=1, keepdim=True) / total_mass
    rot = math_utils.matrix_from_quat(quat_w)
    inertia_w = torch.matmul(rot, torch.matmul(inertia_b, rot.transpose(-2, -1)))
    spin = torch.matmul(inertia_w, ang_vel_w.unsqueeze(-1)).squeeze(-1)
    orbit = mass.unsqueeze(-1) * torch.cross(pos_w - com_pos_w, lin_vel_w - com_lin_vel_w, dim=-1)
    momentum = (spin + orbit).sum(dim=1)
    return momentum.square().sum(dim=1).nan_to_num(posinf=0.0)


def dof_pos_limits(cache):
    data = cache["scene"].scene["robot"].data
    pos = data.joint_pos.torch
    lower, upper = data.soft_joint_pos_limits.torch.unbind(-1)
    return ((lower - pos).relu() + (pos - upper).relu()).sum(dim=1).nan_to_num(posinf=0.0)


def air_time(air, moving):
    return ((air > 0.125) & (air < 0.3)).float().sum(1) * moving


def foot_clearance(height, speed, moving):
    return ((height - 0.0425).abs() * speed).sum(1) * moving


def foot_slip(speed, contact, moving):
    return (speed.square() * (contact > 0)).sum(1) * moving


def head_pose_tracking(error):
    return torch.exp(-(error / 0.5).square()).mean(1).nan_to_num()


def fell_over(robot):
    return robot.data.projected_gravity_b.torch[:, 2] > -0.3420201433


def nan_state(cache):
    scene = cache["scene"].scene
    data = scene["robot"].data
    is_broken = ~torch.isfinite(data.joint_pos.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.joint_vel.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_pos_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_quat_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_lin_vel_w.torch).all(dim=1)
    is_broken |= ~torch.isfinite(data.root_link_ang_vel_w.torch).all(dim=1)
    forces = scene["contact_forces"].data.net_forces_w.torch
    return is_broken | ~torch.isfinite(forces).flatten(1).all(dim=1)


def randomize_com(mask, rng, asset, body_ids, com, steps, cache, max_offset):
    """Widen the reset distribution while retaining each link's startup pose."""
    radius = schedule(steps, 0.003, ((500, 0.005), (1000, 0.01), (1500, max_offset)))
    offset = uniform(rng, -1.0, 1.0, (3,)) * radius[:, None]
    poses = asset.data.body_com_pose_b.torch.clone()
    poses[:, body_ids.long()] = com
    poses[:, body_ids.long(), :3] += offset[:, None]
    asset.set_coms_mask(coms=poses, body_mask=cache["body_mask"], env_mask=wp.from_torch(mask))
