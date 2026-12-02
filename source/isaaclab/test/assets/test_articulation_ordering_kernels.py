# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for shared articulation ordering Warp kernels."""

import numpy as np
import pytest
import warp as wp

from isaaclab.assets.articulation.ordering_kernels import (
    launch_reorder_joint_targets_user_to_backend,
    reorder_generalized_vector_backend_to_user,
    write_3d_user_to_backend_with_indices_and_sim_ids,
    write_3d_user_to_backend_with_mask,
    write_float_user_to_backend_with_indices,
    write_float_user_to_backend_with_mask,
    write_joint_state_user_to_backend_with_indices,
    write_joint_state_user_to_backend_with_indices_kernel,
    write_joint_state_user_to_backend_with_mask,
    write_joint_vel_user_to_backend_with_indices,
    write_joint_vel_user_to_backend_with_mask,
)


@pytest.mark.parametrize(
    "combo, write_effort, write_pos, write_vel, write_act",
    [
        ("effort_only", True, False, False, False),
        ("all_targets", True, True, True, False),
        ("newton_four", True, True, True, True),
    ],
)
def test_reorder_joint_targets_user_to_backend_writes_only_flagged_outputs(
    combo: str,
    write_effort: bool,
    write_pos: bool,
    write_vel: bool,
    write_act: bool,
) -> None:
    """Write only enabled targets in backend joint order."""
    user_effort_np = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    user_pos_np = user_effort_np + 10.0
    user_vel_np = user_effort_np + 20.0
    # Non-identity permutation: backend joint i draws from public joint backend_to_user[i].
    backend_to_user_np = np.asarray([2, 0, 1], dtype=np.int32)

    user_effort = wp.array(user_effort_np, dtype=wp.float32, device="cpu")
    user_pos = wp.array(user_pos_np, dtype=wp.float32, device="cpu")
    user_vel = wp.array(user_vel_np, dtype=wp.float32, device="cpu")
    backend_to_user = wp.array(backend_to_user_np, dtype=wp.int32, device="cpu")

    # Distinct sentinels so gated-off outputs are provably untouched.
    effort_sentinel = np.full_like(user_effort_np, -1.0)
    pos_sentinel = np.full_like(user_effort_np, -2.0)
    vel_sentinel = np.full_like(user_effort_np, -3.0)
    act_sentinel = np.full_like(user_effort_np, -4.0)
    backend_effort = wp.array(effort_sentinel, dtype=wp.float32, device="cpu")
    backend_pos = wp.array(pos_sentinel, dtype=wp.float32, device="cpu")
    backend_vel = wp.array(vel_sentinel, dtype=wp.float32, device="cpu")
    backend_act = wp.array(act_sentinel, dtype=wp.float32, device="cpu")

    launch_reorder_joint_targets_user_to_backend(
        user_effort=user_effort,
        user_pos_target=user_pos,
        user_vel_target=user_vel,
        backend_to_user=backend_to_user,
        write_effort=write_effort,
        write_pos_target=write_pos,
        write_vel_target=write_vel,
        write_joint_act=write_act,
        backend_effort=backend_effort,
        backend_pos_target=backend_pos,
        backend_vel_target=backend_vel,
        backend_joint_act=backend_act,
        device="cpu",
    )

    expected_effort = user_effort_np[:, backend_to_user_np] if write_effort else effort_sentinel
    expected_pos = user_pos_np[:, backend_to_user_np] if write_pos else pos_sentinel
    expected_vel = user_vel_np[:, backend_to_user_np] if write_vel else vel_sentinel
    expected_act = user_effort_np[:, backend_to_user_np] if write_act else act_sentinel
    np.testing.assert_array_equal(backend_effort.numpy(), expected_effort)
    np.testing.assert_array_equal(backend_pos.numpy(), expected_pos)
    np.testing.assert_array_equal(backend_vel.numpy(), expected_vel)
    np.testing.assert_array_equal(backend_act.numpy(), expected_act)


@pytest.mark.parametrize("selection", ["indices", "mask"])
@pytest.mark.parametrize("writer", ["scalar", "float", "velocity", "state"])
def test_fused_identity_writer_supports_aliased_outputs(selection: str, writer: str) -> None:
    """Preserve identity-order writes when public and backend outputs alias."""
    user_to_backend = wp.array(np.asarray([0, 1, 2], dtype=np.int32), dtype=wp.int32, device="cpu")
    env_ids = wp.array(np.asarray([0], dtype=np.int32), dtype=wp.int32, device="cpu")
    user_ids = wp.array(np.asarray([1], dtype=np.int32), dtype=wp.int32, device="cpu")
    env_mask = wp.array(np.asarray([True, False]), dtype=wp.bool, device="cpu")
    user_mask = wp.array(np.asarray([False, True, False]), dtype=wp.bool, device="cpu")
    initial = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    input_data = wp.array(
        np.asarray([[101.0, 102.0, 103.0], [104.0, 105.0, 106.0]], dtype=np.float32),
        dtype=wp.float32,
        device="cpu",
    )

    def expected_with_selected_value(source: np.ndarray, value: float) -> np.ndarray:
        expected = source.copy()
        expected[0, 1] = value
        return expected

    if writer == "scalar":
        data = wp.array(initial, dtype=wp.float32, device="cpu")
        if selection == "indices":
            write_float_user_to_backend_with_indices(
                42.0, env_ids, user_ids, user_to_backend, False, False, data, data, device="cpu"
            )
        else:
            write_float_user_to_backend_with_mask(
                42.0, env_mask, user_mask, user_to_backend, False, data, data, device="cpu"
            )
        np.testing.assert_allclose(data.numpy(), expected_with_selected_value(initial, 42.0))
        return

    if writer == "float":
        data = wp.array(initial, dtype=wp.float32, device="cpu")
        if selection == "indices":
            write_float_user_to_backend_with_indices(
                input_data, env_ids, user_ids, user_to_backend, False, True, data, data, device="cpu"
            )
        else:
            write_float_user_to_backend_with_mask(
                input_data, env_mask, user_mask, user_to_backend, False, data, data, device="cpu"
            )
        np.testing.assert_allclose(data.numpy(), expected_with_selected_value(initial, 102.0))
        return

    initial_velocity = initial + 10.0
    initial_previous_velocity = initial + 20.0
    initial_acceleration = initial + 30.0
    velocity = wp.array(initial_velocity, dtype=wp.float32, device="cpu")
    previous_velocity = wp.array(initial_previous_velocity, dtype=wp.float32, device="cpu")
    acceleration = wp.array(initial_acceleration, dtype=wp.float32, device="cpu")

    if writer == "velocity":
        if selection == "indices":
            wp.launch(
                write_joint_vel_user_to_backend_with_indices,
                dim=(env_ids.shape[0], user_ids.shape[0]),
                inputs=[input_data, env_ids, user_ids, user_to_backend, False, True],
                outputs=[velocity, previous_velocity, acceleration, velocity],
                device="cpu",
            )
        else:
            wp.launch(
                write_joint_vel_user_to_backend_with_mask,
                dim=velocity.shape,
                inputs=[input_data, env_mask, user_mask, user_to_backend, False],
                outputs=[velocity, previous_velocity, acceleration, velocity],
                device="cpu",
            )
        np.testing.assert_allclose(velocity.numpy(), expected_with_selected_value(initial_velocity, 102.0))
        np.testing.assert_allclose(
            previous_velocity.numpy(), expected_with_selected_value(initial_previous_velocity, 102.0)
        )
        np.testing.assert_allclose(acceleration.numpy(), expected_with_selected_value(initial_acceleration, 0.0))
        return

    position_data = wp.array(
        np.asarray([[201.0, 202.0, 203.0], [204.0, 205.0, 206.0]], dtype=np.float32),
        dtype=wp.float32,
        device="cpu",
    )
    velocity_data = wp.array(
        np.asarray([[301.0, 302.0, 303.0], [304.0, 305.0, 306.0]], dtype=np.float32),
        dtype=wp.float32,
        device="cpu",
    )
    initial_position = initial + 40.0
    position = wp.array(initial_position, dtype=wp.float32, device="cpu")
    if selection == "indices":
        wp.launch(
            write_joint_state_user_to_backend_with_indices,
            dim=(env_ids.shape[0], user_ids.shape[0]),
            inputs=[position_data, velocity_data, env_ids, user_ids, user_to_backend, False, True],
            outputs=[position, velocity, previous_velocity, acceleration, position, velocity],
            device="cpu",
        )
    else:
        wp.launch(
            write_joint_state_user_to_backend_with_mask,
            dim=position.shape,
            inputs=[position_data, velocity_data, env_mask, user_mask, user_to_backend, False],
            outputs=[position, velocity, previous_velocity, acceleration, position, velocity],
            device="cpu",
        )
    np.testing.assert_allclose(position.numpy(), expected_with_selected_value(initial_position, 202.0))
    np.testing.assert_allclose(velocity.numpy(), expected_with_selected_value(initial_velocity, 302.0))
    np.testing.assert_allclose(
        previous_velocity.numpy(), expected_with_selected_value(initial_previous_velocity, 302.0)
    )
    np.testing.assert_allclose(acceleration.numpy(), expected_with_selected_value(initial_acceleration, 0.0))


@pytest.mark.parametrize("selection", ["indices", "mask"])
def test_write_3d_user_to_backend_updates_component_buffers(selection: str) -> None:
    """Fuse selected component-array writes into public and backend-order buffers."""
    input_data_np = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) + 1.0
    input_data = wp.array(input_data_np, dtype=wp.float32, device="cpu")
    user_to_backend = wp.array(np.asarray([1, 2, 0], dtype=np.int32), dtype=wp.int32, device="cpu")
    user_data = wp.zeros_like(input_data)
    backend_data = wp.zeros_like(input_data)

    if selection == "indices":
        env_ids = wp.array(np.asarray([0], dtype=np.int32), dtype=wp.int32, device="cpu")
        user_ids = wp.array(np.asarray([0, 2], dtype=np.int32), dtype=wp.int32, device="cpu")
        sim_env_ids = wp.full(env_ids.shape, -1, dtype=wp.int32, device="cpu")
        write_3d_user_to_backend_with_indices_and_sim_ids(
            input_data,
            env_ids,
            user_ids,
            user_to_backend,
            True,
            True,
            user_data,
            backend_data,
            sim_env_ids=sim_env_ids,
            dtype=wp.float32,
            device="cpu",
        )
        np.testing.assert_array_equal(sim_env_ids.numpy(), [0])
    else:
        env_mask = wp.array(np.asarray([True, False]), dtype=wp.bool, device="cpu")
        user_mask = wp.array(np.asarray([True, False, True]), dtype=wp.bool, device="cpu")
        write_3d_user_to_backend_with_mask(
            input_data,
            env_mask,
            user_mask,
            user_to_backend,
            True,
            user_data,
            backend_data,
            dtype=wp.float32,
            device="cpu",
        )

    expected_user = np.zeros_like(input_data_np)
    expected_user[0, [0, 2]] = input_data_np[0, [0, 2]]
    expected_backend = np.zeros_like(input_data_np)
    expected_backend[0, [1, 0]] = input_data_np[0, [0, 2]]
    np.testing.assert_allclose(user_data.numpy(), expected_user)
    np.testing.assert_allclose(backend_data.numpy(), expected_backend)


@pytest.mark.parametrize(("env_dtype", "joint_dtype"), [(wp.int32, wp.int64), (wp.int64, wp.int32)])
def test_joint_state_writer_accepts_selector_widths(env_dtype: type, joint_dtype: type) -> None:
    env_ids = wp.array([1, 0], dtype=env_dtype, device="cpu")
    user_ids = wp.array([2, 0], dtype=joint_dtype, device="cpu")
    user_to_backend = wp.array(np.asarray([1, 2, 0], dtype=np.int32), dtype=wp.int32, device="cpu")
    position = wp.array([[110.0, 111.0], [120.0, 121.0]], dtype=wp.float32, device="cpu")
    velocity = wp.array([[10.0, 11.0], [20.0, 21.0]], dtype=wp.float32, device="cpu")
    user_position = wp.zeros((2, 3), dtype=wp.float32, device="cpu")
    user_velocity = wp.zeros_like(user_position)
    previous_velocity = wp.zeros_like(user_velocity)
    acceleration = wp.ones_like(user_velocity)
    backend_position = wp.zeros_like(user_position)
    backend_velocity = wp.zeros_like(user_velocity)
    kernel = write_joint_state_user_to_backend_with_indices
    if env_dtype != wp.int32 or joint_dtype != wp.int32:
        kernel = write_joint_state_user_to_backend_with_indices_kernel(env_ids, user_ids)
    wp.launch(
        kernel,
        dim=(env_ids.shape[0], user_ids.shape[0]),
        inputs=[position, velocity, env_ids, user_ids, user_to_backend, True, False],
        outputs=[user_position, user_velocity, previous_velocity, acceleration, backend_position, backend_velocity],
        device="cpu",
    )

    np.testing.assert_array_equal(user_position.numpy(), [[121.0, 0.0, 120.0], [111.0, 0.0, 110.0]])
    np.testing.assert_array_equal(backend_position.numpy(), [[120.0, 121.0, 0.0], [110.0, 111.0, 0.0]])


@pytest.mark.parametrize(("num_base_dofs", "correct_signs"), [(0, False), (6, True)])
def test_generalized_force_ordering_with_optional_signs(num_base_dofs, correct_signs):
    """Preserve floating-base forces and optionally correct actuated-joint signs."""
    device = "cpu"  # the kernel body is device-independent
    joint_order = np.array([2, 0, 1], dtype=np.int32)
    signs = np.array([1, -1, 1], dtype=np.int32)
    values = np.arange(1, 2 * (num_base_dofs + len(joint_order)) + 1, dtype=np.float32).reshape(2, -1)
    backend = wp.array(values, dtype=wp.float32, device=device)
    result = wp.zeros_like(backend)
    wp.launch(
        reorder_generalized_vector_backend_to_user,
        dim=result.shape,
        inputs=[
            backend,
            wp.array(joint_order, dtype=wp.int32, device=device),
            wp.array(signs, dtype=wp.int32, device=device) if correct_signs else None,
            num_base_dofs,
            True,
        ],
        outputs=[result],
        device=device,
    )
    expected = values.copy()
    expected[:, num_base_dofs:] = values[:, num_base_dofs:][:, joint_order]
    if correct_signs:
        expected[:, num_base_dofs:] *= signs[joint_order]
    np.testing.assert_array_equal(result.numpy(), expected)
