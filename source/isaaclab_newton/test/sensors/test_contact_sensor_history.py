# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Newton contact sensor history buffers."""

# pyright: reportPrivateUsage=none

import warnings

import torch
import warp as wp
from isaaclab_newton.sensors.contact_sensor.contact_sensor_data import ContactSensorData
from isaaclab_newton.sensors.contact_sensor.contact_sensor_kernels import update_contact_sensor_kernel


def _update(data, total, friction, matrix, matrix_friction, history_length, mask=None):
    """Feed one Newton sample to the single-sensor CPU fixtures."""
    worlds, filters = matrix.shape
    wp.launch(
        update_contact_sensor_kernel,
        dim=(worlds, 1, filters),
        inputs=[
            history_length,
            filters,
            0.0,
            mask,
            1,
            total,
            friction,
            matrix,
            matrix_friction,
            None,
            data._contact_pos_w,
            data._net_forces_w,
            data._force_matrix_w,
            data._net_normal_forces_w,
            data._normal_force_matrix_w,
            data._net_friction_forces_w,
            data._friction_force_matrix_w,
            wp.ones(worlds, dtype=wp.float64, device="cpu"),
            data._net_forces_w_history,
            data._force_matrix_w_history,
            data._net_normal_forces_w_history,
            data._normal_force_matrix_w_history,
            data._net_friction_forces_w_history,
            data._friction_force_matrix_w_history,
            data._current_air_time,
            data._current_contact_time,
            data._last_air_time,
            data._last_contact_time,
        ],
        device="cpu",
    )


def test_force_matrix_history_rolls_newest_first_and_honors_mask():
    """Test newest-first ordering of every history buffer without advancing masked environments.

    Newton's total-force properties return the totals without the base-class PhysX-limitation warning.
    """
    data = ContactSensorData()
    data.create_buffers(2, 1, 1, 3, True, False, False, "cpu", track_friction_forces=True)

    # Each buffer gets a distinct scale so a mis-wired history shows up as a wrong value.
    buffers = {
        "net_forces_w": 1.0,
        "force_matrix_w": 10.0,
        "normal_force_matrix_w": -9990.0,
        "net_friction_forces_w": 1000.0,
        "friction_force_matrix_w": 10000.0,
        "net_normal_forces_w": -999.0,
    }
    for value, mask_values in ((1.0, [True, True]), (2.0, [True, True]), (3.0, [True, False])):
        _update(
            data,
            wp.full(2, wp.vec3(value), device="cpu"),
            wp.full(2, wp.vec3(1000.0 * value), device="cpu"),
            wp.full((2, 1), wp.vec3(10.0 * value), device="cpu"),
            wp.full((2, 1), wp.vec3(10000.0 * value), device="cpu"),
            history_length=3,
            mask=wp.array(mask_values, dtype=wp.bool, device="cpu"),
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        histories = {name: getattr(data, f"{name}_history").torch for name in buffers}
        torch.testing.assert_close(data.net_forces_w.torch, torch.tensor([3.0, 2.0]).view(2, 1, 1).expand(2, 1, 3))
        torch.testing.assert_close(
            data.force_matrix_w.torch, torch.tensor([30.0, 20.0]).view(2, 1, 1, 1).expand(2, 1, 1, 3)
        )
        assert data.friction_forces_w is data.net_friction_forces_w
    assert not [item for item in caught if issubclass(item.category, UserWarning)]

    for name, scale in buffers.items():
        history = histories[name]
        for env, values in enumerate(((3.0, 2.0, 1.0), (2.0, 1.0, 0.0))):
            for history_index, value in enumerate(values):
                expected = torch.full_like(history[env, history_index], scale * value)
                torch.testing.assert_close(history[env, history_index], expected, msg=name)


def test_copy_from_newton_decomposes_normal_and_friction_forces():
    """Test aggregate and filtered total-force decomposition."""
    data = ContactSensorData()
    data.create_buffers(1, 1, 2, 1, True, False, False, "cpu", track_friction_forces=True)
    total_force = wp.array([(3.0, 4.0, 0.0)], dtype=wp.vec3f, device="cpu")
    total_friction = wp.array([(0.0, 4.0, 0.0)], dtype=wp.vec3f, device="cpu")
    force_matrix = wp.array(
        [[(1.0, 2.0, 0.0), (0.0, 0.0, 3.0)]],
        dtype=wp.vec3f,
        ndim=2,
        device="cpu",
    )
    friction_matrix = wp.array(
        [[(0.0, 2.0, 0.0), (0.0, 0.0, 1.0)]],
        dtype=wp.vec3f,
        ndim=2,
        device="cpu",
    )
    _update(data, total_force, total_friction, force_matrix, friction_matrix, history_length=1)

    torch.testing.assert_close(data.net_forces_w.torch, torch.tensor([[[3.0, 4.0, 0.0]]]))
    torch.testing.assert_close(data.net_normal_forces_w.torch, torch.tensor([[[3.0, 0.0, 0.0]]]))
    torch.testing.assert_close(data.net_friction_forces_w.torch, torch.tensor([[[0.0, 4.0, 0.0]]]))
    torch.testing.assert_close(
        data.force_matrix_w.torch,
        torch.tensor([[[[1.0, 2.0, 0.0], [0.0, 0.0, 3.0]]]]),
    )
    torch.testing.assert_close(
        data.normal_force_matrix_w.torch,
        torch.tensor([[[[1.0, 0.0, 0.0], [0.0, 0.0, 2.0]]]]),
    )
    torch.testing.assert_close(
        data.friction_force_matrix_w.torch,
        torch.tensor([[[[0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]]]),
    )
