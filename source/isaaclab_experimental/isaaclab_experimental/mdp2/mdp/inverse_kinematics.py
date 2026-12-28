# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inverse kinematics actions for articulations in interactive scenes."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal

import torch
import warp as wp

from isaaclab.utils import clone, instantiate, replace
from isaaclab.utils.warp.math import velocity_at_offset

from ..config import Action, Entity, SubsetSelector, episode_length
from ..terms import Implementation, State, Term

if TYPE_CHECKING:
    from isaaclab_newton.controllers import NewtonDifferentialIKControllerCfg

    from isaaclab.assets import Articulation
    from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg

    from ..eager import TermContext


_POSITION_AXES = (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
_IDENTITY_TOOL_OFFSET = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def differential_ik(
    joints: SubsetSelector,
    body: SubsetSelector,
    controller: NewtonDifferentialIKControllerCfg,
    *,
    command_type: Literal["position", "pose"] = "pose",
    use_relative_mode: bool = False,
    body_offset: tuple[float, float, float, float, float, float, float] = _IDENTITY_TOOL_OFFSET,
    scale: float | tuple[float, ...] = 1.0,
    offset: float | tuple[float, ...] = 0.0,
    clip: dict[str, tuple[float, float]] | None = None,
    clip_to_soft_joint_limits: bool = False,
    null_space_joint_pos_target: Literal["default", "center"] = "default",
) -> Action:
    """Control one tool in the robot root frame with Newton's differential IK.

    Args:
        joints: Controlled joints of the robot.
        body: A selector matching one body of the same robot.
        controller: Newton solver method and fixed gains. Position commands default to weighting only the XYZ axes.
        command_type: XYZ position [m], or position followed by orientation.
        use_relative_mode: Interpret the command as a displacement from the tool pose at the start of the control
            step. Use a rotation vector [rad] for relative poses and an XYZW quaternion for absolute poses.
        body_offset: Tool pose in the selected body's frame as XYZ [m] and an XYZW quaternion.
        scale: Multiplier shared by all command components or given per component.
        offset: Offset added to the scaled command, per component or for all components.
        clip: Bounds for the scaled and offset command, matched by regex against ``pos_x``, ``pos_y``, ``pos_z``
            and, for relative pose commands, ``rot_x``, ``rot_y``, ``rot_z``.
        clip_to_soft_joint_limits: Clamp the resulting joint targets to the robot's soft limits.
        null_space_joint_pos_target: Posture to track when null-space posture control is enabled. Use the default
            joint positions or the centers of the soft limits.
    """
    if joints.entity != body.entity:
        raise ValueError("Differential IK needs joint and body selectors of the same robot.")
    if command_type not in ("position", "pose"):
        raise ValueError(f"Unsupported differential IK command type: {command_type!r}.")
    robot = Entity(joints.entity)
    width = 3 if command_type == "position" else (6 if use_relative_mode else 7)
    return Action(
        Term(
            init=_init_differential_ik,
            torch=_apply_differential_ik,
            warp=_apply_differential_ik,
            shape=("worlds", width),
            state={"last_step": State(initial=-1.0), "target": State(("worlds", 7))},
        ),
        inputs={
            "robot": robot,
            "joint_ids": joints,
            "body_ids": body,
            "joint_pos": robot.joint_pos,
            "root_pose": robot.root_link_pose_w,
            "body_poses": robot.body_link_pose_w,
            "limits": robot.soft_joint_pos_limits,
            "episode_length": episode_length,
        },
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={
            "controller": controller,
            "width": width,
            "use_relative_mode": use_relative_mode,
            "body_offset": body_offset,
            "scale": scale,
            "offset": offset,
            "clip": clip,
            "clip_to_soft_joint_limits": clip_to_soft_joint_limits,
            "null_space_joint_pos_target": null_space_joint_pos_target,
        },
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


def _init_differential_ik(ctx: TermContext, **params) -> None:
    ctx.cache["ik"] = _DifferentialIK(ctx, **params)


class _DifferentialIK:
    """Held solver ports and command settings for one use. All poses and Jacobians at the ports use the root frame."""

    def __init__(
        self,
        ctx: TermContext,
        *,
        controller: NewtonDifferentialIKControllerCfg,
        width: int,
        use_relative_mode: bool,
        body_offset: tuple[float, float, float, float, float, float, float],
        scale: float | tuple[float, ...],
        offset: float | tuple[float, ...],
        clip: dict[str, tuple[float, float]] | None,
        clip_to_soft_joint_limits: bool,
        null_space_joint_pos_target: Literal["default", "center"],
    ) -> None:
        robot = ctx.entity("robot")
        bodies = ctx.inputs["body_ids"]
        if len(bodies) != 1:
            raise ValueError(
                f"Differential IK needs one end effector, but {ctx.selectors['body_ids']} matched {len(bodies)}."
            )
        self.body = int(bodies.item())
        if robot.is_fixed_base and self.body == 0:
            raise ValueError("A fixed base has no end-effector Jacobian.")
        self.jacobian_body = self.body - int(robot.is_fixed_base)

        joint_ids = ctx.inputs["joint_ids"]
        device = str(joint_ids.device)
        if width == 3 and controller.axis_weight is None:
            controller = replace(controller, axis_weight=_POSITION_AXES)
        controller_instance = controller.class_type(controller, ctx.num_worlds, len(joint_ids), device)
        self.solver = controller_instance.newton_controller
        self.ports = self.solver.input()
        missing_gains = [
            name
            for name in ("bandwidth", "damping", "null_space_stiffness", "null_space_damping")
            if getattr(self.ports, name) is not None
        ]
        if missing_gains:
            raise ValueError(f"Differential IK requires fixed controller gains for {', '.join(missing_gains)}.")

        if controller.use_joint_limit_avoidance:
            lower, upper = ctx.inputs["limits"][:, joint_ids].unbind(-1)
            bounded = lower.isfinite() & upper.isfinite()
            # Newton requires finite pairs. Use the controller wrapper's inactive range for unbounded joints.
            controller_instance.set_joint_pos_limits(
                torch.where(bounded, lower, -1.0e9), torch.where(bounded, upper, 1.0e9)
            )
        if controller.use_null_space_posture_control:
            if null_space_joint_pos_target == "default":
                posture = robot.data.default_joint_pos.torch[:, joint_ids]
            elif null_space_joint_pos_target == "center":
                posture = ctx.inputs["limits"][:, joint_ids].mean(dim=-1)
            else:
                raise ValueError(f"Invalid null-space joint position target: {null_space_joint_pos_target!r}.")
            if not posture.isfinite().all():
                raise ValueError(
                    f"Differential IK null-space joint position target {null_space_joint_pos_target!r} must be finite."
                )
            self.ports.q_des_null = wp.from_torch(posture.flatten())

        self.out = self.solver.output()
        self.dt = ctx.scene_data.sim.get_physics_dt()
        self.body_offset = wp.transformf(*body_offset)
        self.use_relative_mode = use_relative_mode
        self.clip_to_soft_joint_limits = clip_to_soft_joint_limits
        self.num_base_dofs = robot.num_base_dofs

        parameters = torch.empty((width, 4), dtype=torch.float32, device="cpu")
        parameters[:, 0] = torch.as_tensor(scale, device="cpu")
        parameters[:, 1] = torch.as_tensor(offset, device="cpu")
        if clip is None:
            parameters[:, 2], parameters[:, 3] = -torch.inf, torch.inf
        else:
            from isaaclab.envs.mdp.actions.task_space_actions import _resolve_task_space_clip

            names = ["pos_x", "pos_y", "pos_z"]
            if width == 6:
                names.extend(("rot_x", "rot_y", "rot_z"))
            elif width == 7:
                names.extend(("quat_x", "quat_y", "quat_z", "quat_w"))
            parameters[:, 2:] = _resolve_task_space_clip(clip, names, 1, "cpu")[0]
        self.command_parameters = wp.array(parameters.numpy(), dtype=wp.vec4f, device=device)


def _apply_differential_ik(
    action: wp.array | torch.Tensor,
    robot: Articulation,
    joint_ids: wp.array | torch.Tensor,
    joint_pos: wp.array | torch.Tensor,
    root_pose: wp.array | torch.Tensor,
    body_poses: wp.array | torch.Tensor,
    limits: wp.array | torch.Tensor,
    joint_pos_target: wp.array | torch.Tensor,
    episode_length: wp.array | torch.Tensor,
    target: wp.array | torch.Tensor,
    last_step: wp.array | torch.Tensor,
    mask: wp.array | torch.Tensor | None,
    cache: dict,
) -> None:
    ik: _DifferentialIK = cache["ik"]
    action, joint_ids, mask = _as_warp(action), _as_warp(joint_ids), _as_warp(mask)
    worlds, device = action.shape[0], action.device
    ports = ik.ports
    ports.desired_tool_pose_world = (
        wp.from_torch(target, dtype=wp.transformf) if isinstance(target, torch.Tensor) else target.view(wp.transformf)
    )
    wp.launch(
        _update_ik_frame,
        dim=(worlds, joint_ids.shape[0]),
        inputs=[
            _as_warp(root_pose, wp.transformf),
            _as_warp(body_poses[:, ik.body], wp.transformf),
            _as_warp(joint_pos),
            robot.data.body_link_jacobian_w.warp[:, ik.jacobian_body],
            joint_ids,
            ik.num_base_dofs,
            ik.body_offset,
        ],
        outputs=[ports.tool_pose_world, ports.jacobian_tool_world, ports.joint_q],
        device=device,
    )
    wp.launch(
        _latch_ik_target,
        dim=worlds,
        inputs=[
            action,
            ik.command_parameters,
            ik.use_relative_mode,
            ports.tool_pose_world,
            _as_warp(episode_length),
            _as_warp(last_step),
            mask,
        ],
        outputs=[ports.desired_tool_pose_world],
        device=device,
    )
    ik.solver.step(inputs=ports, outputs=ik.out, dt=ik.dt)
    wp.launch(
        _write_ik_joints,
        dim=worlds,
        inputs=[
            joint_ids,
            ports.tool_pose_world,
            ports.joint_q,
            ik.out.joint_q_target,
            _as_warp(limits, wp.vec2f),
            ik.clip_to_soft_joint_limits,
            mask,
        ],
        outputs=[_as_warp(joint_pos_target)],
        device=device,
    )


def _as_warp(value: wp.array | torch.Tensor | None, dtype: type | None = None) -> wp.array | None:
    return wp.from_torch(value, dtype=dtype) if isinstance(value, torch.Tensor) else value


"""Differential IK kernels."""


@wp.kernel
def _update_ik_frame(
    root_pose: wp.array(dtype=wp.transformf),
    body_pose: wp.array(dtype=wp.transformf),
    joint_pos: wp.array2d(dtype=float),
    jacobian_w: wp.array3d(dtype=float),
    joint_ids: wp.array(dtype=int),
    num_base_dofs: int,
    body_offset: wp.transformf,
    tool_pose: wp.array(dtype=wp.transformf),
    jacobian: wp.array3d(dtype=float),
    joint_q: wp.array(dtype=float),
):
    """Fill the solver ports with root-frame tool kinematics and current joint positions."""
    world, slot = wp.tid()
    joint = joint_ids[slot]
    root_inverse = wp.transform_inverse(root_pose[world])
    body_in_root = root_inverse * body_pose[world]
    if slot == 0:
        tool_pose[world] = body_in_root * body_offset

    col = joint + num_base_dofs
    linear_w = wp.vec3f(jacobian_w[world, 0, col], jacobian_w[world, 1, col], jacobian_w[world, 2, col])
    angular_w = wp.vec3f(jacobian_w[world, 3, col], jacobian_w[world, 4, col], jacobian_w[world, 5, col])
    arm = wp.transform_vector(body_in_root, wp.transform_get_translation(body_offset))
    angular = wp.transform_vector(root_inverse, angular_w)
    linear = velocity_at_offset(wp.spatial_vector(wp.transform_vector(root_inverse, linear_w), angular), arm)
    for axis in range(3):
        jacobian[world, axis, slot] = linear[axis]
        jacobian[world, axis + 3, slot] = angular[axis]
    joint_q[world * joint_ids.shape[0] + slot] = joint_pos[world, joint]


@wp.kernel
def _latch_ik_target(
    action: wp.array2d(dtype=float),
    parameters: wp.array(dtype=wp.vec4f),
    is_relative: bool,
    tool_pose: wp.array(dtype=wp.transformf),
    episode_length: wp.array(dtype=int),
    last_step: wp.array(dtype=float),
    mask: wp.array(dtype=bool),
    target: wp.array(dtype=wp.transformf),
):
    """Set the tool target from the first command of the control step in each active world."""
    world = wp.tid()
    step = float(episode_length[world])
    if (mask and not mask[world]) or last_step[world] == step:
        return

    command = wp.vector(length=7, dtype=float)
    for column in range(action.shape[1]):
        settings = parameters[column]
        value = action[world, column] * settings[0] + settings[1]
        # Clamping NaN would turn it into a bound and move the arm.
        command[column] = value if wp.isnan(value) else wp.clamp(value, settings[2], settings[3])

    current = tool_pose[world]
    position = wp.vec3f(command[0], command[1], command[2])
    orientation = wp.transform_get_rotation(current)
    if is_relative:
        position += wp.transform_get_translation(current)
    if action.shape[1] == 7:
        absolute = wp.quatf(command[3], command[4], command[5], command[6])
        length = wp.length(absolute)
        if length > 0.0 and wp.isfinite(length):
            orientation = absolute / length
    else:
        rotation = wp.vec3f(command[3], command[4], command[5])
        delta = wp.quat_from_axis_angle(wp.normalize(rotation), wp.length(rotation))
        orientation = delta * orientation

    target[world] = wp.transformf(position, orientation)
    last_step[world] = step


@wp.kernel
def _write_ik_joints(
    joint_ids: wp.array(dtype=int),
    tool_pose: wp.array(dtype=wp.transformf),
    joint_q: wp.array(dtype=float),
    solved_q: wp.array(dtype=float),
    limits: wp.array2d(dtype=wp.vec2f),
    should_clamp: bool,
    mask: wp.array(dtype=bool),
    joint_pos_target: wp.array2d(dtype=float),
):
    """Write joint targets for active worlds and hold the entire arm when a solve fails."""
    world = wp.tid()
    if mask and not mask[world]:
        return

    count = joint_ids.shape[0]
    start = world * count
    hold = wp.length(wp.transform_get_rotation(tool_pose[world])) == 0.0
    for slot in range(count):
        if not wp.isfinite(solved_q[start + slot]):
            hold = True
            break
    for slot in range(count):
        joint = joint_ids[slot]
        value = joint_q[start + slot] if hold else solved_q[start + slot]
        if should_clamp:
            bounds = limits[world, joint]
            value = wp.clamp(value, bounds[0], bounds[1])
        joint_pos_target[world, joint] = value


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
