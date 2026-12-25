# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inverse kinematics actions for articulations in interactive scenes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import clone, instantiate
from isaaclab.utils import math as math_utils

from ..config import Action, Entity, episode_length
from ..terms import Implementation, State, Term

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg

    from ..eager import TermContext


def differential_ik(cfg: DifferentialInverseKinematicsActionCfg) -> Action:
    """Control a tool in the robot root frame with Lab's differential IK controller.

    Commands start with XYZ in metres. Pose commands append either a relative rotation vector in
    radians or an absolute XYZW quaternion. By default the controller solves at each physics
    step outside CUDA graphs, holding the tool target for the control step. Only active worlds
    receive new joint targets.
    """
    robot = Entity(cfg.asset_name)
    width = 3 if cfg.controller.command_type == "position" else (6 if cfg.controller.use_relative_mode else 7)
    return Action(
        Term(
            init=_init_differential_ik,
            torch=_apply_differential_ik,
            shape=("worlds", width),
            capturable=False,
            state={
                "last_step": State(initial=-1.0),
                "target_pos": State(("worlds", 3)),
                "target_quat": State(("worlds", 4)),
            },
        ),
        inputs={
            "robot": robot,
            "joint_ids": robot.joints(*cfg.joint_names),
            "body_ids": robot.bodies(cfg.body_name),
            "joint_pos": robot.joint_pos,
            "root_pose": robot.root_link_pose_w,
            "body_poses": robot.body_link_pose_w,
            "limits": robot.soft_joint_pos_limits,
            "episode_length": episode_length,
        },
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"cfg": cfg},
    )


def pink_ik(cfg: PinkInverseKinematicsActionCfg) -> Action:
    """Control end effectors and hands with Pink on the root task of an interactive scene.

    Each frame takes XYZ in metres relative to the environment origin and an XYZW quaternion, both
    in world axes. Hand joint positions in radians follow the poses. Pink runs on the host.
    """
    width = 7 * len(cfg.target_eef_link_names) + cfg.controller.num_hand_joints
    robot = Entity(cfg.asset_name)
    outputs = {"joint_pos_target": robot.joint_pos_target}
    if cfg.enable_gravity_compensation:
        outputs["joint_effort_target"] = robot.joint_effort_target
    return Action(
        Term(
            init=_init_pink,
            torch=Implementation(compute=_apply_pink, reset=_reset_pink),
            shape=("worlds", width),
            capturable=False,
            state={"last_step": State(initial=-1.0)},
        ),
        inputs={"episode_length": episode_length},
        outputs=outputs,
        params={"cfg": cfg, "width": width},
    )


def _init_differential_ik(ctx: TermContext, *, cfg: DifferentialInverseKinematicsActionCfg) -> None:
    from isaaclab.controllers import DifferentialIKController

    robot = ctx.entity("robot")
    joint_pos = ctx.inputs["joint_pos"]
    device = str(joint_pos.device)
    joints = ctx.inputs["joint_ids"]
    bodies = ctx.inputs["body_ids"]
    if len(bodies) != 1:
        raise ValueError(f"Differential IK needs one end effector, but {cfg.body_name!r} matched {len(bodies)}.")
    body = int(bodies.item())
    if robot.is_fixed_base and body == 0:
        raise ValueError("A fixed base has no end-effector Jacobian.")
    controller = DifferentialIKController(cfg.controller, ctx.num_worlds, device)
    if cfg.controller.joint_limit_avoidance_gain > 0:
        limits = ctx.inputs["limits"][0, joints]
        controller.set_joint_pos_limits(limits[:, 0], limits[:, 1])

    # Fixed-base Jacobians omit the root row. Floating-base Jacobians include the base DoFs.
    ctx.cache.update(
        controller=controller,
        body=body,
        jacobian_body=body - int(robot.is_fixed_base),
        jacobian_joints=joints + robot.num_base_dofs,
        scale=joint_pos.new_tensor(cfg.scale),
        offset=joint_pos.new_tensor(cfg.offset),
    )
    if cfg.body_offset is not None:
        ctx.cache["position"] = joint_pos.new_tensor(cfg.body_offset.pos).expand(ctx.num_worlds, -1)
        ctx.cache["rotation"] = joint_pos.new_tensor(cfg.body_offset.rot).expand(ctx.num_worlds, -1)
    if cfg.clip is not None:
        from isaaclab.envs.mdp.actions.task_space_actions import _resolve_task_space_clip

        names = ["pos_x", "pos_y", "pos_z"]
        if controller.action_dim == 6:
            names.extend(("rot_x", "rot_y", "rot_z"))
        elif controller.action_dim == 7:
            names.extend(("quat_x", "quat_y", "quat_z", "quat_w"))
        ctx.cache["clip"] = _resolve_task_space_clip(cfg.clip, names, ctx.num_worlds, device)


def _tool_frame(
    robot: Articulation, root_pose: torch.Tensor, body_pose: torch.Tensor, cache: dict
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Express the tool pose and geometric Jacobian in the articulation's root frame."""
    pos, quat = math_utils.subtract_frame_transforms(
        root_pose[:, :3], root_pose[:, 3:], body_pose[:, :3], body_pose[:, 3:]
    )
    # Joint indexing copies the selected columns, so rotating them leaves the simulation data intact.
    jacobian = robot.data.body_link_jacobian_w.torch[:, cache["jacobian_body"], :, cache["jacobian_joints"]]
    rotation = math_utils.matrix_from_quat(math_utils.quat_inv(root_pose[:, 3:]))
    jacobian[:, :3] = torch.bmm(rotation, jacobian[:, :3])
    jacobian[:, 3:] = torch.bmm(rotation, jacobian[:, 3:])
    if "position" in cache:
        arm = math_utils.quat_apply(quat, cache["position"])
        jacobian[:, :3] += torch.linalg.cross(jacobian[:, 3:], arm[:, :, None], dim=1)
        pos, quat = math_utils.combine_frame_transforms(pos, quat, cache["position"], cache["rotation"])
    return pos, quat, jacobian


def _apply_differential_ik(
    action: torch.Tensor,
    robot: Articulation,
    joint_ids: torch.Tensor,
    joint_pos: torch.Tensor,
    root_pose: torch.Tensor,
    body_poses: torch.Tensor,
    limits: torch.Tensor,
    joint_pos_target: torch.Tensor,
    episode_length: torch.Tensor,
    last_step: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    mask: torch.Tensor | None,
    cache: dict,
    cfg: DifferentialInverseKinematicsActionCfg,
) -> None:
    controller = cache["controller"]
    pos, quat, jacobian = _tool_frame(robot, root_pose, body_poses[:, cache["body"]], cache)
    command = action * cache["scale"] + cache["offset"]
    if cfg.clip is not None:
        bounds = cache["clip"]
        command = command.clamp(bounds[..., 0], bounds[..., 1])

    # A relative command starts at the first physics step's pose. Keep that target while solving
    # against the latest joint state, even if only some worlds entered this subtask or reset.
    new = last_step != episode_length
    if mask is not None:
        new &= mask
    controller.set_command(command, pos, quat)
    torch.where(new[:, None], controller.ee_pos_des, target_pos, out=target_pos)
    torch.where(new[:, None], controller.ee_quat_des, target_quat, out=target_quat)
    torch.where(new, episode_length, last_step, out=last_step)
    controller.ee_pos_des.copy_(target_pos)
    controller.ee_quat_des.copy_(target_quat)

    current = joint_pos[:, joint_ids]
    target = controller.compute(pos, quat, jacobian, current)
    target = torch.where(quat.norm(dim=-1, keepdim=True) != 0, target, current)
    if cfg.clip_to_soft_joint_limits:
        bounds = limits[:, joint_ids]
        target = target.clamp(bounds[..., 0], bounds[..., 1])
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, joint_ids])
    joint_pos_target[:, joint_ids] = target


def _init_pink(ctx: TermContext, *, cfg: PinkInverseKinematicsActionCfg, width: int) -> None:
    from ...envs.mdp2_scene_data import InteractiveSceneData

    scene_data = ctx.scene_data
    if not isinstance(scene_data, InteractiveSceneData):
        raise TypeError("Pink IK needs an interactive scene with an articulation.")
    # Pink and its robot-specific subclasses consume this subset of the environment. They resolve
    # joint names into their config, so give each instance its own copy.
    env = SimpleNamespace(
        scene=scene_data.scene, sim=scene_data.sim, device=scene_data.scene.device, num_envs=ctx.num_worlds
    )
    bound_cfg = clone(cfg)
    bound_cfg.asset_name = ctx.selectors["joint_pos_target"].entity
    bound_cfg.controller.articulation_name = bound_cfg.asset_name
    controller = instantiate(bound_cfg, env)
    if controller.action_dim != width:
        raise ValueError(f"Expected {width} Pink command columns, but the controller takes {controller.action_dim}.")
    ctx.cache["controller"] = controller


def _reset_pink(mask: torch.Tensor, cache: dict, last_step: torch.Tensor, **_) -> None:
    ids = mask.nonzero(as_tuple=True)[0]
    if ids.numel():
        cache["controller"].reset(ids)
        last_step[ids] = -1


def _apply_pink(
    action: torch.Tensor,
    mask: torch.Tensor | None,
    cache: dict,
    episode_length: torch.Tensor,
    last_step: torch.Tensor,
    **_,
) -> None:
    if mask is not None:
        raise ValueError("Pink controls the whole batch. Bind it to the root task without a condition.")
    controller = cache["controller"]
    if (last_step != episode_length).any():
        controller.process_actions(action)
        last_step.copy_(episode_length)
    controller.apply_actions()
