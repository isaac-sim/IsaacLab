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
from isaaclab.utils.string import string_to_callable

from ..config import Action, Entity, SubsetSelector, episode_length
from ..terms import Implementation, State, Term

if TYPE_CHECKING:
    from isaaclab_newton.controllers import NewtonDifferentialIKControllerCfg

    from isaaclab.assets import Articulation
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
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
    dt: float | None = None,
) -> Action:
    """Control one tool in the robot root frame with Newton's differential IK.

    Args:
        joints: Controlled joints of the robot.
        body: A selector matching one body of the same robot.
        controller: Newton solver method and gains. Position commands default to weighting only the XYZ axes.
        command_type: XYZ position [m], or position followed by orientation.
        use_relative_mode: Interpret the command as a displacement from the tool pose at the start of the control
            step. Use a rotation vector [rad] for relative poses and an XYZW quaternion for absolute poses.
        body_offset: Tool pose in the selected body's frame as XYZ [m] and an XYZW quaternion.
        scale: Multiplier shared by all command components or given per component.
        offset: Offset added to the scaled command, per component or for all components.
        clip: Bounds for the scaled and offset command, matched by regex against ``pos_x``, ``pos_y``, ``pos_z``
            and, for relative pose commands, ``rot_x``, ``rot_y``, ``rot_z``.
        clip_to_soft_joint_limits: Clamp the resulting joint targets to the robot's soft limits.
        dt: Duration [s] used to integrate each solve's joint velocity. Defaults to the physics time step.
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
            "dt": dt,
        },
    )


def differential_ik_from_cfg(cfg: DifferentialInverseKinematicsActionCfg) -> Action:
    """Convert a stock MDP1 differential IK action config to a Newton-backed MDP2 action.

    MDP1 gains apply per solve, so the converted action uses an integration duration of 1 second.

    Raises:
        ValueError: If the config uses a custom action or controller class.
    """
    from isaaclab_newton.controllers import NewtonDifferentialIKControllerCfg

    from isaaclab.controllers import DifferentialIKController
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

    for configured, stock in (
        (cfg.class_type, DifferentialInverseKinematicsAction),
        (cfg.controller.class_type, DifferentialIKController),
    ):
        message = f"Differential IK conversion requires the stock {stock.__name__} class type."
        try:
            resolved = string_to_callable(configured) if isinstance(configured, str) else configured
        except (AttributeError, ImportError, ValueError) as exc:
            raise ValueError(message) from exc
        if resolved is not stock:
            raise ValueError(message)

    legacy = cfg.controller
    params = legacy.ik_params
    damping = None
    match legacy.ik_method:
        case "dls":
            method = {"ik_method": "damped_least_squares"}
            damping = params["lambda_val"]
        case "pinv":
            method = {"ik_method": "pseudo_inverse"}
        case "svd":
            method = {"ik_method": "truncated_svd", "truncated_svd_threshold": params["min_singular_value"]}
        case "trans":
            method = {"ik_method": "transpose"}
        case "adaptive_dls":
            if params["lambda_min"] == params["lambda_max"]:
                method = {"ik_method": "damped_least_squares"}
                damping = params["lambda_min"]
            else:
                method = {
                    "ik_method": "adaptive_damping",
                    "adaptive_damping_min": params["lambda_min"],
                    "adaptive_damping_max": params["lambda_max"],
                    "adaptive_damping_threshold": params["sigma_thresh"],
                }
        case _:
            raise ValueError(f"Unsupported differential IK method: {legacy.ik_method!r}.")

    orientation_weight = legacy.orientation_weight
    if isinstance(orientation_weight, (int, float)):
        orientation_weight = (orientation_weight,) * 3
    axis_weight = None
    if legacy.command_type == "pose" and orientation_weight is not None:
        axis_weight = (1.0, 1.0, 1.0, *orientation_weight)
    uses_avoidance = legacy.joint_limit_avoidance_gain > 0
    controller = NewtonDifferentialIKControllerCfg(
        bandwidth=params["k_val"] if legacy.ik_method in ("pinv", "svd", "trans") else 1.0,
        damping=damping,
        axis_weight=axis_weight,
        use_joint_limit_avoidance=uses_avoidance,
        joint_limit_avoidance_gain=legacy.joint_limit_avoidance_gain,
        joint_limit_avoidance_margin=legacy.joint_limit_avoidance_margin,
        null_space_axes=_POSITION_AXES if uses_avoidance else None,
        null_space_damping=0.0 if uses_avoidance else None,
        **method,
    )

    robot = Entity(cfg.asset_name)
    return differential_ik(
        robot.joints(*cfg.joint_names),
        robot.bodies(cfg.body_name),
        controller,
        command_type=legacy.command_type,
        use_relative_mode=legacy.use_relative_mode,
        body_offset=_IDENTITY_TOOL_OFFSET if cfg.body_offset is None else (*cfg.body_offset.pos, *cfg.body_offset.rot),
        scale=cfg.scale,
        offset=cfg.offset,
        clip=cfg.clip,
        clip_to_soft_joint_limits=cfg.clip_to_soft_joint_limits,
        dt=1.0,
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
        dt: float | None,
    ) -> None:
        robot = ctx.entity("robot")
        bodies = ctx.inputs["body_ids"]
        if len(bodies) != 1:
            raise ValueError(
                f"Differential IK needs one end effector, but {ctx.selectors['body_ids']} matched {len(bodies)}."
            )
        if robot.is_fixed_base and int(bodies.item()) == 0:
            raise ValueError("A fixed base has no end-effector Jacobian.")

        joint_ids = ctx.inputs["joint_ids"]
        device = str(joint_ids.device)
        if width == 3 and controller.axis_weight is None:
            controller = replace(controller, axis_weight=_POSITION_AXES)
        controller_instance = controller.class_type(controller, ctx.num_worlds, len(joint_ids), device)
        if controller.use_joint_limit_avoidance:
            limits = ctx.inputs["limits"][0, joint_ids]
            bounded = limits.isfinite().all(dim=-1)
            # Newton requires finite pairs. Use the controller wrapper's inactive range for unbounded joints.
            controller_instance.set_joint_pos_limits(
                torch.where(bounded, limits[:, 0], -1.0e9), torch.where(bounded, limits[:, 1], 1.0e9)
            )

        self.solver = controller_instance.newton_controller
        self.ports, self.out = self.solver.input(), self.solver.output()
        self.ports.desired_tool_pose_world = wp.from_torch(ctx.state["target"], dtype=wp.transformf)
        self.dt = wp.full(1, ctx.scene_data.sim.get_physics_dt() if dt is None else dt, dtype=wp.float32, device=device)
        self.body_offset = wp.transformf(*body_offset)
        self.use_relative_mode = use_relative_mode
        self.clip_to_soft_joint_limits = clip_to_soft_joint_limits
        self.jacobian_body_offset = int(robot.is_fixed_base)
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
    body_ids: wp.array | torch.Tensor,
    joint_pos: wp.array | torch.Tensor,
    root_pose: wp.array | torch.Tensor,
    body_poses: wp.array | torch.Tensor,
    limits: wp.array | torch.Tensor,
    joint_pos_target: wp.array | torch.Tensor,
    episode_length: wp.array | torch.Tensor,
    last_step: wp.array | torch.Tensor,
    mask: wp.array | torch.Tensor | None,
    cache: dict,
) -> None:
    ik: _DifferentialIK = cache["ik"]
    if isinstance(action, torch.Tensor):
        action, joint_ids, body_ids, joint_pos, joint_pos_target, episode_length, last_step = map(
            wp.from_torch, (action, joint_ids, body_ids, joint_pos, joint_pos_target, episode_length, last_step)
        )
        root_pose = wp.from_torch(root_pose, dtype=wp.transformf)
        body_poses = wp.from_torch(body_poses, dtype=wp.transformf)
        limits = wp.from_torch(limits, dtype=wp.vec2f)
        mask = wp.from_torch(mask) if mask is not None else None

    worlds, device = action.shape[0], action.device
    ports = ik.ports
    wp.launch(
        _update_ik_frame,
        dim=(worlds, joint_ids.shape[0]),
        inputs=[
            root_pose,
            body_poses,
            joint_pos,
            robot.data.body_link_jacobian_w.warp,
            joint_ids,
            body_ids,
            ik.jacobian_body_offset,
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
            episode_length,
            last_step,
            mask,
        ],
        outputs=[ports.desired_tool_pose_world],
        device=device,
    )
    ik.solver.step(inputs=ports, outputs=ik.out, dt=ik.dt)
    wp.launch_tiled(
        _write_ik_joints,
        dim=worlds,
        inputs=[
            joint_ids,
            ports.tool_pose_world,
            ports.joint_q,
            ik.out.joint_q_target,
            limits,
            ik.clip_to_soft_joint_limits,
            mask,
        ],
        outputs=[joint_pos_target],
        block_dim=32,
        device=device,
    )


"""Differential IK kernels."""


@wp.kernel
def _update_ik_frame(
    root_pose: wp.array(dtype=wp.transformf),
    body_poses: wp.array2d(dtype=wp.transformf),
    joint_pos: wp.array2d(dtype=float),
    jacobian_w: wp.array4d(dtype=float),
    joint_ids: wp.array(dtype=int),
    body_ids: wp.array(dtype=int),
    jacobian_body_offset: int,
    num_base_dofs: int,
    body_offset: wp.transformf,
    tool_pose: wp.array(dtype=wp.transformf),
    jacobian: wp.array3d(dtype=float),
    joint_q: wp.array(dtype=float),
):
    world, slot = wp.tid()
    body = body_ids[0]
    joint = joint_ids[slot]
    root_inverse = wp.transform_inverse(root_pose[world])
    body_in_root = root_inverse * body_poses[world, body]
    if slot == 0:
        tool_pose[world] = body_in_root * body_offset

    row = body - jacobian_body_offset
    col = joint + num_base_dofs
    linear_w = wp.vec3f(jacobian_w[world, row, 0, col], jacobian_w[world, row, 1, col], jacobian_w[world, row, 2, col])
    angular_w = wp.vec3f(jacobian_w[world, row, 3, col], jacobian_w[world, row, 4, col], jacobian_w[world, row, 5, col])
    arm = wp.transform_vector(body_in_root, wp.transform_get_translation(body_offset))
    angular = wp.transform_vector(root_inverse, angular_w)
    linear = wp.transform_vector(root_inverse, linear_w) + wp.cross(angular, arm)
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
    world = wp.tid()
    step = float(episode_length[world])
    if (mask and not mask[world]) or last_step[world] == step:
        return

    command = wp.vector(length=7, dtype=float)
    for column in range(action.shape[1]):
        settings = parameters[column]
        value = action[world, column] * settings[0] + settings[1]
        command[column] = value if wp.isnan(value) else wp.clamp(value, settings[2], settings[3])

    current = tool_pose[world]
    position = wp.vec3f(command[0], command[1], command[2])
    orientation = wp.transform_get_rotation(current)
    if is_relative:
        position += wp.transform_get_translation(current)
    if action.shape[1] == 6:
        rotation = wp.vec3f(command[3], command[4], command[5])
        angle = wp.length(rotation)
        delta = wp.quatf(0.5 * rotation, 1.0)
        if angle > 1.0e-6:
            delta = wp.quat_from_axis_angle(rotation / angle, angle)
        orientation = delta * orientation
    elif action.shape[1] == 7:
        absolute = wp.quatf(command[3], command[4], command[5], command[6])
        length = wp.length(absolute)
        if length > 0.0 and wp.isfinite(length):
            orientation = absolute / length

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
    world, lane = wp.tid()
    if mask and not mask[world]:
        return

    count = joint_ids.shape[0]
    start = world * count
    failed = int(0)
    for slot in range(lane, count, wp.block_dim()):
        if not wp.isfinite(solved_q[start + slot]):
            failed = 1
    # A failed solve holds every joint of the world.
    invalid = wp.tile_max(wp.tile(failed))
    hold = invalid[0] != 0 or wp.length(wp.transform_get_rotation(tool_pose[world])) == 0.0
    for slot in range(lane, count, wp.block_dim()):
        joint = joint_ids[slot]
        value = joint_q[start + slot] if hold else solved_q[start + slot]
        if should_clamp and not wp.isnan(value):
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
