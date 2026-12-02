# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-torch tests for :class:`OperationalSpaceController` against an independent reference law (no simulator)."""

import pytest
import torch

from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.math import compute_pose_error, matrix_from_quat, quat_from_matrix, subtract_frame_transforms

pytestmark = pytest.mark.pr


_NUM_ENVS = 4
_NUM_DOF = 7


def _random_quat(generator: torch.Generator) -> torch.Tensor:
    """Random unit quaternions in ``(x, y, z, w)`` order, shape (``_NUM_ENVS``, 4)."""
    quat = torch.randn(_NUM_ENVS, 4, generator=generator)
    return quat / quat.norm(dim=-1, keepdim=True)


def _reference_efforts(
    cfg: OperationalSpaceControllerCfg,
    command: torch.Tensor,
    task_frame_pose_b: torch.Tensor | None,
    jacobian_b: torch.Tensor,
    ee_pose_b: torch.Tensor,
    ee_vel_b: torch.Tensor,
    ee_force_b: torch.Tensor,
    mass_matrix: torch.Tensor,
    gravity: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    nullspace_joint_pos_target: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the operational-space law independently in Torch.

    Gains, selection axes, and targets are built here from the config and the raw command, and rotated from the
    task frame into the root frame, so the reference is independent of the controller's own state.
    """
    num_envs, _, num_dof = jacobian_b.shape
    joint_efforts = torch.zeros(num_envs, num_dof)

    if task_frame_pose_b is None:
        task_frame_pose_b = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).repeat(num_envs, 1)
    frame_pos_b = task_frame_pose_b[:, :3]
    rot_task_b = matrix_from_quat(task_frame_pose_b[:, 3:])

    def to_root_frame(axis_values) -> torch.Tensor:
        """Block-rotate per-axis task-frame values into a root-frame 6x6 matrix."""
        task = torch.diag_embed(torch.as_tensor(axis_values, dtype=torch.float).expand(num_envs, 6))
        root = torch.zeros_like(task)
        root[:, 0:3, 0:3] = rot_task_b @ task[:, 0:3, 0:3] @ rot_task_b.mT
        root[:, 3:6, 3:6] = rot_task_b @ task[:, 3:6, 3:6] @ rot_task_b.mT
        return root

    def to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
        """Rodrigues rotation through the matrix exponential of the skew-symmetric matrix."""
        skew = torch.zeros(num_envs, 3, 3)
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -axis_angle[:, 2], axis_angle[:, 1], -axis_angle[:, 0]
        return torch.linalg.matrix_exp(skew - skew.mT)

    # split the command into targets and impedance parameters
    target_sizes = [7 if target_type == "pose_abs" else 6 for target_type in cfg.target_types]
    impedance_size = {"fixed": 0, "variable_kp": 6, "variable": 12}[cfg.impedance_mode]
    *targets, impedance = torch.split(command, [*target_sizes, impedance_size], dim=-1)
    if cfg.impedance_mode == "fixed":
        stiffness = torch.as_tensor(cfg.motion_stiffness_task, dtype=torch.float).expand(num_envs, 6)
    else:
        stiffness = impedance[:, :6].clamp(*cfg.motion_stiffness_limits_task)
    if cfg.impedance_mode == "variable":
        damping_ratio = impedance[:, 6:].clamp(*cfg.motion_damping_ratio_limits_task)
    else:
        damping_ratio = torch.as_tensor(cfg.motion_damping_ratio_task, dtype=torch.float).expand(num_envs, 6)
    motion_axes = torch.tensor(cfg.motion_control_axes_task, dtype=torch.float)
    motion_p_gains = motion_axes * stiffness
    motion_d_gains = 2.0 * motion_p_gains.sqrt() * damping_ratio

    # resolve the targets in the root frame
    desired_ee_pose_b = None
    desired_ee_wrench_b = None
    for target_type, target in zip(cfg.target_types, targets):
        if target_type == "wrench_abs":
            force_b = (rot_task_b @ target[:, :3].unsqueeze(-1)).squeeze(-1)
            torque_b = (rot_task_b @ target[:, 3:].unsqueeze(-1)).squeeze(-1) + torch.cross(
                frame_pos_b, force_b, dim=-1
            )
            desired_ee_wrench_b = torch.cat([force_b, torque_b], dim=-1)
            continue
        if target_type == "pose_abs":
            desired_pos_task = target[:, :3]
            desired_rot_task = matrix_from_quat(target[:, 3:] / target[:, 3:].norm(dim=-1, keepdim=True))
        else:
            # pose_rel: displace the current end-effector pose expressed in the task frame
            ee_pos_task = (rot_task_b.mT @ (ee_pose_b[:, :3] - frame_pos_b).unsqueeze(-1)).squeeze(-1)
            ee_rot_task = rot_task_b.mT @ matrix_from_quat(ee_pose_b[:, 3:])
            desired_pos_task = ee_pos_task + target[:, :3]
            desired_rot_task = to_matrix(target[:, 3:]) @ ee_rot_task
        desired_pos_b = frame_pos_b + (rot_task_b @ desired_pos_task.unsqueeze(-1)).squeeze(-1)
        desired_quat_b = quat_from_matrix(rot_task_b @ desired_rot_task)
        desired_ee_pose_b = torch.cat([desired_pos_b, desired_quat_b], dim=-1)

    os_mass_matrix_b = torch.zeros(num_envs, 6, 6)
    mass_matrix_inv = None

    if desired_ee_pose_b is not None:
        pose_error_b = torch.cat(
            compute_pose_error(
                ee_pose_b[:, :3],
                ee_pose_b[:, 3:],
                desired_ee_pose_b[:, :3],
                desired_ee_pose_b[:, 3:],
                rot_error_type="axis_angle",
            ),
            dim=-1,
        )
        des_ee_acc_b = to_root_frame(motion_p_gains) @ pose_error_b.unsqueeze(-1) + to_root_frame(motion_d_gains) @ (
            -ee_vel_b
        ).unsqueeze(-1)
        selection_motion_b = to_root_frame(motion_axes)
        if cfg.inertial_dynamics_decoupling:
            mass_matrix_inv = torch.inverse(mass_matrix)
            if cfg.partial_inertial_dynamics_decoupling:
                os_mass_matrix_b[:, 0:3, 0:3] = torch.inverse(
                    jacobian_b[:, 0:3] @ mass_matrix_inv @ jacobian_b[:, 0:3].mT
                )
                os_mass_matrix_b[:, 3:6, 3:6] = torch.inverse(
                    jacobian_b[:, 3:6] @ mass_matrix_inv @ jacobian_b[:, 3:6].mT
                )
            else:
                os_mass_matrix_b[:] = torch.inverse(jacobian_b @ mass_matrix_inv @ jacobian_b.mT)
            os_command_forces_b = os_mass_matrix_b @ des_ee_acc_b
        else:
            os_command_forces_b = des_ee_acc_b
        os_command_forces_b = selection_motion_b @ os_command_forces_b
        joint_efforts += (jacobian_b.mT @ os_command_forces_b).squeeze(-1)

    if desired_ee_wrench_b is not None:
        force_axes = torch.tensor(cfg.contact_wrench_control_axes_task, dtype=torch.float)
        if cfg.contact_wrench_stiffness_task is not None:
            measured_wrench_b = torch.zeros(num_envs, 6)
            measured_wrench_b[:, 0:3] = ee_force_b
            measured_wrench_b[:, 3:6] = desired_ee_wrench_b[:, 3:6]
            contact_wrench_p_gains = force_axes * torch.as_tensor(cfg.contact_wrench_stiffness_task, dtype=torch.float)
            wrench_command_b = desired_ee_wrench_b.unsqueeze(-1) + to_root_frame(contact_wrench_p_gains) @ (
                desired_ee_wrench_b - measured_wrench_b
            ).unsqueeze(-1)
        else:
            wrench_command_b = desired_ee_wrench_b.unsqueeze(-1)
        selection_force_b = to_root_frame(force_axes)
        joint_efforts += (jacobian_b.mT @ selection_force_b @ wrench_command_b).squeeze(-1)

    if cfg.gravity_compensation:
        joint_efforts += gravity

    if cfg.nullspace_control == "position":
        if cfg.inertial_dynamics_decoupling and not cfg.partial_inertial_dynamics_decoupling:
            jacobian_pinv_transpose = os_mass_matrix_b @ jacobian_b @ mass_matrix_inv
        else:
            jacobian_pinv_transpose = torch.pinverse(jacobian_b).mT
        nullspace_jacobian_transpose = torch.eye(n=num_dof) - jacobian_b.mT @ jacobian_pinv_transpose
        nullspace_p_gain = cfg.nullspace_stiffness
        nullspace_d_gain = 2.0 * nullspace_p_gain**0.5 * cfg.nullspace_damping_ratio
        joint_acc_nullspace = (
            nullspace_p_gain * (nullspace_joint_pos_target - joint_pos) + nullspace_d_gain * (-joint_vel)
        ).unsqueeze(-1)
        joint_efforts += (nullspace_jacobian_transpose @ mass_matrix @ joint_acc_nullspace).squeeze(-1)

    return joint_efforts


_SCENARIOS = {
    "pose_abs": dict(target_types=["pose_abs"]),
    "pose_rel": dict(target_types=["pose_rel"]),
    "pose_rel_task_frame": dict(target_types=["pose_rel"], task_frame=True),
    "pose_abs_task_frame": dict(target_types=["pose_abs"], task_frame=True),
    "pose_abs_decoupled": dict(target_types=["pose_abs"], inertial_dynamics_decoupling=True, task_frame=True),
    "pose_abs_partial_decoupled": dict(
        target_types=["pose_abs"],
        inertial_dynamics_decoupling=True,
        partial_inertial_dynamics_decoupling=True,
        task_frame=True,
    ),
    "pose_abs_gravity": dict(target_types=["pose_abs"], gravity_compensation=True, task_frame=True),
    "pose_abs_nullspace": dict(
        target_types=["pose_abs"],
        inertial_dynamics_decoupling=True,
        nullspace_control="position",
        task_frame=True,
    ),
    "pose_abs_nullspace_without_inertia": dict(target_types=["pose_abs"], nullspace_control="position"),
    "pose_abs_nullspace_partial_inertia": dict(
        target_types=["pose_abs"],
        nullspace_control="position",
        inertial_dynamics_decoupling=True,
        partial_inertial_dynamics_decoupling=True,
    ),
    "wrench_only": dict(
        target_types=["wrench_abs"],
        motion_control_axes_task=(0, 0, 0, 0, 0, 0),
        contact_wrench_control_axes_task=(1, 1, 1, 1, 1, 1),
        task_frame=True,
    ),
    "wrench_open_loop": dict(
        target_types=["pose_abs", "wrench_abs"],
        motion_control_axes_task=(1, 1, 0, 1, 1, 1),
        contact_wrench_control_axes_task=(0, 0, 1, 0, 0, 0),
        task_frame=True,
    ),
    "wrench_closed_loop": dict(
        target_types=["pose_abs", "wrench_abs"],
        motion_control_axes_task=(1, 1, 0, 1, 1, 1),
        contact_wrench_control_axes_task=(0, 0, 1, 0, 0, 0),
        contact_wrench_stiffness_task=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        task_frame=True,
    ),
    "wrench_closed_loop_decoupled": dict(
        target_types=["pose_abs", "wrench_abs"],
        contact_wrench_stiffness_task=0.5,
        contact_wrench_control_axes_task=(0, 0, 1, 0, 0, 0),
        inertial_dynamics_decoupling=True,
        gravity_compensation=True,
        nullspace_control="position",
        task_frame=True,
    ),
    "wrench_decoupled_partial_axes": dict(
        target_types=["pose_abs", "wrench_abs"],
        motion_control_axes_task=(1, 1, 0, 1, 1, 1),
        contact_wrench_control_axes_task=(0, 0, 1, 0, 0, 0),
        contact_wrench_stiffness_task=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        inertial_dynamics_decoupling=True,
        task_frame=True,
    ),
    "variable_kp": dict(target_types=["pose_abs"], impedance_mode="variable_kp", task_frame=True),
    "variable": dict(target_types=["pose_abs"], impedance_mode="variable", task_frame=True),
    "hybrid_variable_kp_decoupled": dict(
        target_types=["pose_abs", "wrench_abs"],
        impedance_mode="variable_kp",
        motion_control_axes_task=(0, 1, 1, 1, 1, 1),
        contact_wrench_control_axes_task=(1, 0, 0, 0, 0, 0),
        inertial_dynamics_decoupling=True,
        task_frame=True,
    ),
    "hybrid_variable_decoupled": dict(
        target_types=["pose_abs", "wrench_abs"],
        impedance_mode="variable",
        motion_control_axes_task=(0, 1, 1, 1, 1, 1),
        contact_wrench_control_axes_task=(1, 0, 0, 0, 0, 0),
        inertial_dynamics_decoupling=True,
        task_frame=True,
    ),
}


@pytest.mark.parametrize("scenario_name", list(_SCENARIOS))
def test_compute_matches_operational_space_law(scenario_name: str) -> None:
    """The controller matches an independent operational-space reference."""
    generator = torch.Generator().manual_seed(0)
    scenario = dict(_SCENARIOS[scenario_name])
    task_frame = scenario.pop("task_frame", False)
    cfg = OperationalSpaceControllerCfg(
        motion_stiffness_task=(120.0, 130.0, 140.0, 15.0, 16.0, 17.0),
        motion_damping_ratio_task=(1.0, 1.1, 0.9, 1.0, 1.2, 0.8),
        **scenario,
    )
    controller = OperationalSpaceController(cfg, num_envs=_NUM_ENVS, device="cpu")

    ee_pose_b = torch.cat([0.4 * torch.randn(_NUM_ENVS, 3, generator=generator), _random_quat(generator)], dim=-1)
    ee_vel_b = 0.2 * torch.randn(_NUM_ENVS, 6, generator=generator)
    ee_force_b = 3.0 * torch.randn(_NUM_ENVS, 3, generator=generator)
    jacobian_b = torch.randn(_NUM_ENVS, 6, _NUM_DOF, generator=generator)
    factor = torch.randn(_NUM_ENVS, _NUM_DOF, _NUM_DOF, generator=generator)
    mass_matrix = factor @ factor.mT + 3.0 * torch.eye(_NUM_DOF)  # SPD
    gravity = 0.5 * torch.randn(_NUM_ENVS, _NUM_DOF, generator=generator)
    joint_pos = 0.3 * torch.randn(_NUM_ENVS, _NUM_DOF, generator=generator)
    joint_vel = 0.2 * torch.randn(_NUM_ENVS, _NUM_DOF, generator=generator)
    nullspace_target = 0.1 * torch.randn(_NUM_ENVS, _NUM_DOF, generator=generator)
    task_frame_pose_b = (
        torch.cat([0.2 * torch.randn(_NUM_ENVS, 3, generator=generator), _random_quat(generator)], dim=-1)
        if task_frame
        else None
    )

    command = []
    for target_type in cfg.target_types:
        if target_type == "pose_abs":
            command.append(
                torch.cat([0.3 * torch.randn(_NUM_ENVS, 3, generator=generator), _random_quat(generator)], dim=-1)
            )
        elif target_type == "pose_rel":
            command.append(0.1 * torch.randn(_NUM_ENVS, 6, generator=generator))
        else:
            command.append(5.0 * torch.randn(_NUM_ENVS, 6, generator=generator))
    if cfg.impedance_mode in ("variable_kp", "variable"):
        command.append(torch.rand(_NUM_ENVS, 6, generator=generator) * 150.0 + 50.0)
    if cfg.impedance_mode == "variable":
        command.append(torch.rand(_NUM_ENVS, 6, generator=generator) * 2.0)
    command = torch.cat(command, dim=-1)

    controller.set_command(command.clone(), current_ee_pose_b=ee_pose_b, current_task_frame_pose_b=task_frame_pose_b)
    actual = controller.compute(
        jacobian_b=jacobian_b,
        current_ee_pose_b=ee_pose_b,
        current_ee_vel_b=ee_vel_b,
        current_ee_force_b=ee_force_b,
        mass_matrix=mass_matrix,
        gravity=gravity,
        current_joint_pos=joint_pos,
        current_joint_vel=joint_vel,
        nullspace_joint_pos_target=nullspace_target,
    )
    reference = _reference_efforts(
        cfg,
        command,
        task_frame_pose_b,
        jacobian_b,
        ee_pose_b,
        ee_vel_b,
        ee_force_b,
        mass_matrix,
        gravity,
        joint_pos,
        joint_vel,
        nullspace_target,
    )
    torch.testing.assert_close(actual, reference, atol=1e-3, rtol=1e-3)


# The damping branch (cholesky_ex info -> nonzero -> eigh -> scatter) runs on CUDA in production.
@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU_AND_DEFAULT_CUDA))
@pytest.mark.parametrize("partial_inertial_decoupling", [False, True])
def test_inertial_decoupling_damps_near_singular_directions(device, partial_inertial_decoupling):
    """Finite near-singular modes must not amplify commands or couple retained tasks to posture control."""
    cfg = OperationalSpaceControllerCfg(
        target_types=["pose_abs"],
        inertial_dynamics_decoupling=True,
        partial_inertial_dynamics_decoupling=partial_inertial_decoupling,
        nullspace_control="position",
        nullspace_stiffness=1.0,
    )
    controller = OperationalSpaceController(cfg, num_envs=4, device=device)
    pose = torch.zeros(4, 7, device=device)
    pose[:, -1] = 1.0
    controller.set_command(pose)

    # Known task directions, rotated within each translation/rotation block.
    basis = torch.eye(6, device=device)
    basis[:2, :2] = basis[3:5, 3:5] = torch.tensor([[0.6, -0.8], [0.8, 0.6]], device=device)
    scales = torch.ones(4, 6, device=device)
    scales[0] = torch.tensor([0.5, 0.7, 1.0, 0.4, 0.6, 0.9], device=device)
    scales[1, 0] = scales[2, 3] = 0.002
    scales[3] = 0.0
    masses = torch.arange(2.0, 9.0, device=device)
    joint_basis = torch.eye(7, device=device)
    joint_basis[0, 0] = joint_basis[6, 6] = 0.6
    joint_basis[0, 6], joint_basis[6, 0] = -0.8, 0.8
    mass = (joint_basis @ torch.diag(masses) @ joint_basis.mT).repeat(4, 1, 1)
    jacobian = torch.zeros(4, 6, 7, device=device)
    jacobian[:, :, :6] = basis @ torch.diag_embed(scales * masses[:6].sqrt())
    jacobian = jacobian @ joint_basis.mT
    acceleration = torch.arange(1.0, 7.0, device=device).repeat(4, 1)
    inputs = dict(
        jacobian_b=jacobian,
        mass_matrix=mass,
        current_ee_pose_b=pose,
        current_ee_vel_b=-acceleration / 20.0,
        current_joint_pos=torch.zeros(4, 7, device=device),
        current_joint_vel=torch.zeros(4, 7, device=device),
    )
    efforts = controller.compute(**inputs)
    retained = scales > 0.1
    # All nonzero weak modes are below the lower threshold: the scalar damped response is s / (s² + d).
    damping = cfg.inertia_conditioning_thresholds[0]
    gains = torch.where(retained, scales.clamp_min(0.1).reciprocal(), scales / (scales.square() + damping))
    expected = torch.zeros_like(efforts)
    expected[:, :6] = masses[:6].sqrt() * (acceleration @ basis) * gains
    expected = expected @ joint_basis.mT
    torch.testing.assert_close(efforts, expected, atol=2e-4, rtol=2e-4)

    # Batch composition must not change the result when only some environments need damping.
    for env_id in range(4):
        single_controller = OperationalSpaceController(cfg, num_envs=1, device=device)
        single_controller.set_command(pose[env_id : env_id + 1])
        single_efforts = single_controller.compute(**{key: value[env_id : env_id + 1] for key, value in inputs.items()})
        torch.testing.assert_close(single_efforts[0], efforts[env_id], atol=2e-4, rtol=2e-4)

    # Full inertia decoupling must isolate every retained task direction from posture torques.
    if not partial_inertial_decoupling:
        with_posture = controller.compute(
            **inputs, nullspace_joint_pos_target=torch.ones_like(efforts) @ joint_basis.mT
        )
        null_acceleration = (jacobian @ torch.linalg.solve(mass, (with_posture - efforts).unsqueeze(-1))).squeeze(-1)
        torch.testing.assert_close(
            (null_acceleration @ basis) * retained, torch.zeros(4, 6, device=device), atol=2e-4, rtol=0.0
        )
        expected_null = masses.expand_as(efforts).clone()
        expected_null[:, :6] *= 1.0 - scales * gains
        expected_null = expected_null @ joint_basis.mT
        torch.testing.assert_close(with_posture - efforts, expected_null, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU_AND_DEFAULT_CUDA))
def test_inertial_decoupling_smoothly_releases_weak_directions(device):
    """Task and posture efforts are continuous at both conditioning thresholds."""
    cfg = OperationalSpaceControllerCfg(
        target_types=["pose_abs"],
        inertial_dynamics_decoupling=True,
        nullspace_control="position",
        nullspace_stiffness=1.0,
        inertia_conditioning_thresholds=(1e-4, 1e-3),
    )
    lower, upper = cfg.inertia_conditioning_thresholds
    offsets = torch.tensor([1 - 1e-5, 1.0, 1 + 1e-5], device=device)
    ratios = torch.cat((lower * offsets, torch.tensor([(lower + upper) / 2], device=device), upper * offsets))
    num_envs = len(ratios)
    controller = OperationalSpaceController(cfg, num_envs=num_envs, device=device)
    pose = torch.zeros(num_envs, 7, device=device)
    pose[:, -1] = 1.0
    controller.set_command(pose)
    jacobian = torch.eye(6, 7, device=device).repeat(num_envs, 1, 1)
    jacobian[:, 0, 0] = ratios.sqrt()
    inputs = dict(
        jacobian_b=jacobian,
        mass_matrix=torch.eye(7, device=device).repeat(num_envs, 1, 1),
        current_ee_pose_b=pose,
        current_ee_vel_b=torch.full((num_envs, 6), -0.05, device=device),
        current_joint_pos=torch.zeros(num_envs, 7, device=device),
        current_joint_vel=torch.zeros(num_envs, 7, device=device),
    )
    task_efforts = controller.compute(**inputs).clone()
    posture_efforts = controller.compute(**inputs, nullspace_joint_pos_target=torch.ones(num_envs, 7, device=device))
    posture_efforts = posture_efforts - task_efforts

    # Damping equals the lower threshold below the band, halves at its midpoint, and vanishes above it.
    reference_damping = torch.tensor([lower, lower / 2, 0.0], device=device)
    response = ratios[[1, 3, 5]] / (ratios[[1, 3, 5]] + reference_damping)
    torch.testing.assert_close(task_efforts[[1, 3, 5], 0], response / ratios[[1, 3, 5]].sqrt())
    torch.testing.assert_close(posture_efforts[[1, 3, 5], 0], 1.0 - response)
    for efforts in (task_efforts, posture_efforts):
        torch.testing.assert_close(efforts[:3, 0], efforts[1, 0].expand(3), atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(efforts[-3:, 0], efforts[5, 0].expand(3), atol=2e-4, rtol=1e-5)
    torch.testing.assert_close(task_efforts[:, 1:6], torch.ones(num_envs, 5, device=device))
    torch.testing.assert_close(posture_efforts[:, 1:6], torch.zeros(num_envs, 5, device=device))
    torch.testing.assert_close(posture_efforts[:, 6], torch.ones(num_envs, device=device))


@pytest.mark.parametrize(
    "thresholds",
    [(0.0, 1e-4), (1e-3, 1e-4), (1e-4, 1e-4), (1e-4, 1.1), (1e-4, float("nan"))],
    ids=["nonpositive", "inverted", "equal", "upper_above_one", "non_finite"],
)
def test_inertial_decoupling_rejects_invalid_conditioning_thresholds(thresholds):
    """Non-positive, inverted or equal, above-one, and non-finite conditioning thresholds are rejected."""
    cfg = OperationalSpaceControllerCfg(target_types=["pose_abs"], inertia_conditioning_thresholds=thresholds)
    with pytest.raises(ValueError, match="conditioning thresholds"):
        OperationalSpaceController(cfg, num_envs=1, device="cpu")


@pytest.mark.parametrize("partial_inertial_decoupling", [False, True])
def test_inertial_decoupling_handles_singular_task_inertia(partial_inertial_decoupling: bool):
    """Inertial decoupling produces finite efforts for rank-deficient Jacobians in a mixed batch."""
    num_envs = 3
    num_joints = 7
    cfg = OperationalSpaceControllerCfg(
        target_types=["pose_abs"],
        inertial_dynamics_decoupling=True,
        partial_inertial_dynamics_decoupling=partial_inertial_decoupling,
    )
    target_pose = torch.tensor([[0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(num_envs, 1)
    jacobian = torch.zeros(num_envs, 6, num_joints)
    jacobian[:, :6, :6] = torch.eye(6)
    jacobian[1, 1] = 0.0  # singular translational task-space inertia
    jacobian[2, 5] = 0.0  # singular rotational task-space inertia
    current_pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(num_envs, 1)
    expected = torch.zeros(num_envs, num_joints)
    expected[:, 0] = 10.0

    controller = OperationalSpaceController(cfg, num_envs=num_envs, device="cpu")
    controller.set_command(target_pose)
    joint_efforts = controller.compute(
        jacobian_b=jacobian,
        current_ee_pose_b=current_pose,
        current_ee_vel_b=torch.zeros(num_envs, 6),
        mass_matrix=torch.eye(num_joints).repeat(num_envs, 1, 1),
    )
    torch.testing.assert_close(joint_efforts, expected)


def test_reset_clears_the_task_space_targets() -> None:
    """After a reset no target is commanded, so only gravity compensation remains."""
    cfg = OperationalSpaceControllerCfg(
        target_types=["pose_abs", "wrench_abs"],
        gravity_compensation=True,
        # closed-loop force control, so a stale measured wrench would surface as torque
        contact_wrench_stiffness_task=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0),
        contact_wrench_control_axes_task=(0, 0, 1, 0, 0, 0),
    )
    controller = OperationalSpaceController(cfg, num_envs=_NUM_ENVS, device="cpu")
    generator = torch.Generator().manual_seed(0)
    ee_pose_b = torch.cat([0.4 * torch.randn(_NUM_ENVS, 3, generator=generator), _random_quat(generator)], dim=-1)
    gravity = 0.5 * torch.randn(_NUM_ENVS, _NUM_DOF, generator=generator)
    command = torch.cat(
        [
            torch.cat([0.3 * torch.randn(_NUM_ENVS, 3, generator=generator), _random_quat(generator)], dim=-1),
            5.0 * torch.randn(_NUM_ENVS, 6, generator=generator),
        ],
        dim=-1,
    )
    controller.set_command(command, current_ee_pose_b=ee_pose_b)
    # step once while commanded to populate the measured-wrench state;
    # only then does the reset have stale state to clear
    controller.compute(
        jacobian_b=torch.randn(_NUM_ENVS, 6, _NUM_DOF, generator=generator),
        current_ee_pose_b=ee_pose_b,
        current_ee_vel_b=0.2 * torch.randn(_NUM_ENVS, 6, generator=generator),
        current_ee_force_b=3.0 * torch.randn(_NUM_ENVS, 3, generator=generator),
        gravity=gravity,
    )
    controller.reset()

    efforts = controller.compute(
        jacobian_b=torch.randn(_NUM_ENVS, 6, _NUM_DOF, generator=generator),
        current_ee_pose_b=ee_pose_b,
        current_ee_vel_b=0.2 * torch.randn(_NUM_ENVS, 6, generator=generator),
        current_ee_force_b=3.0 * torch.randn(_NUM_ENVS, 3, generator=generator),
        gravity=gravity,
    )
    torch.testing.assert_close(efforts, gravity, atol=1e-4, rtol=1e-4)


def _pose_abs_controller(num_envs: int) -> OperationalSpaceController:
    cfg = OperationalSpaceControllerCfg(target_types=["pose_abs"], inertial_dynamics_decoupling=False)
    return OperationalSpaceController(cfg, num_envs=num_envs, device="cpu")


def test_pose_abs_target_quaternion_is_normalized():
    """Scaling an absolute pose quaternion must not change the target orientation or the commanded efforts."""
    num_envs = 2
    unit_quat = torch.tensor([[0.0, 0.0, 0.3826834, 0.9238795]]).repeat(num_envs, 1)  # 45 deg about z
    unit_target = torch.cat([torch.tensor([[0.1, 0.0, 0.0]]).repeat(num_envs, 1), unit_quat], dim=-1)
    scaled_target = unit_target.clone()
    scaled_target[0, 3:7] *= 3.0
    scaled_target[1, 3:7] *= -0.25  # sign flip encodes the same rotation

    current_pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(num_envs, 1)
    jacobian = torch.zeros(num_envs, 6, 7)
    jacobian[:, :6, :6] = torch.eye(6)

    efforts = []
    for target in (unit_target, scaled_target):
        controller = _pose_abs_controller(num_envs)
        controller.set_command(target, current_ee_pose_b=current_pose)
        torch.testing.assert_close(
            torch.linalg.norm(controller.desired_ee_pose_task[:, 3:7], dim=-1), torch.ones(num_envs)
        )
        efforts.append(
            controller.compute(
                jacobian_b=jacobian, current_ee_pose_b=current_pose, current_ee_vel_b=torch.zeros(num_envs, 6)
            )
        )

    torch.testing.assert_close(efforts[0], efforts[1])
    assert torch.isfinite(efforts[1]).all()


def test_pose_abs_degenerate_quaternion_falls_back_to_current_orientation():
    """Zero and non-finite quaternions keep the current orientation, or identity without a current pose."""
    num_envs = 3
    current_quat = torch.tensor([[0.0, 0.7071068, 0.0, 0.7071068]]).repeat(num_envs, 1)  # 90 deg about y
    current_pose = torch.cat([torch.zeros(num_envs, 3), current_quat], dim=-1)
    target = torch.zeros(num_envs, 7)
    target[0, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    target[1, 3:7] = 0.0
    target[2, 3:7] = torch.tensor([float("nan"), 0.0, 0.0, 1.0])

    controller = _pose_abs_controller(num_envs)
    controller.set_command(target, current_ee_pose_b=current_pose)
    torch.testing.assert_close(controller.desired_ee_pose_task[0, 3:7], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(controller.desired_ee_pose_task[1:, 3:7], current_quat[1:])

    controller = _pose_abs_controller(num_envs)
    controller.set_command(target)
    torch.testing.assert_close(
        controller.desired_ee_pose_task[1:, 3:7], torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(num_envs - 1, 1)
    )


def test_task_frame_conversion_preserves_absolute_target():
    """A rounded pose command must resolve to the same root-frame target through either reference frame."""
    osc = OperationalSpaceController(OperationalSpaceControllerCfg(target_types=["pose_abs"]), num_envs=1, device="cpu")
    target_b = torch.tensor([[0.5, -0.4, 0.6, 0.707, 0.0, 0.0, 0.707]])
    # root frame: the command is the target itself
    osc.set_command(target_b.clone())
    via_root = osc.desired_ee_pose_b.clone()
    # task frame at the (normalized) target: the command expresses the target relative to that frame
    task_frame_pose_b = target_b.clone()
    task_frame_pose_b[:, 3:] /= torch.linalg.vector_norm(task_frame_pose_b[:, 3:], dim=-1, keepdim=True)
    command = target_b.clone()
    command[:, :3], command[:, 3:7] = subtract_frame_transforms(
        task_frame_pose_b[:, :3], task_frame_pose_b[:, 3:], target_b[:, :3], target_b[:, 3:7]
    )
    osc.set_command(command, current_task_frame_pose_b=task_frame_pose_b)

    torch.testing.assert_close(via_root, osc.desired_ee_pose_b, atol=1e-6, rtol=0.0)
