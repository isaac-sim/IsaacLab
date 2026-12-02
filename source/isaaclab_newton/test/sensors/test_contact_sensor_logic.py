# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim-free tests for the Newton contact sensor: history buffers and body/shape selector patterns."""

# pyright: reportPrivateUsage=none

import warnings

import pytest
import torch
import warp as wp
from isaaclab_newton.physics.newton_backend import _compile_label_pattern
from isaaclab_newton.sensors.contact_sensor.contact_sensor_data import ContactSensorData
from isaaclab_newton.sensors.contact_sensor.contact_sensor_kernels import (
    copy_from_newton_kernel,
    update_contact_sensor_kernel,
)
from newton._src.utils.selection import match_labels

from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE

pytestmark = pytest.mark.pr


def test_force_matrix_history_rolls_newest_first_and_honors_mask():
    """Test newest-first ordering of every history buffer without advancing masked environments.

    Newton's total-force properties return the totals without the base-class PhysX-limitation warning.
    """
    data = ContactSensorData()
    data.create_buffers(2, 1, 1, 3, True, False, False, "cpu", track_friction_forces=True)
    elapsed_since_update = wp.ones((2,), dtype=wp.float64, device="cpu")

    # Each buffer gets a distinct scale so a mis-wired history shows up as a wrong value.
    buffers = {
        "net_forces_w": 1.0,
        "force_matrix_w": 10.0,
        "normal_force_matrix_w": 100.0,
        "net_friction_forces_w": 1000.0,
        "friction_force_matrix_w": 10000.0,
        "net_normal_forces_w": 100000.0,
    }
    for value, mask_values in ((1.0, [True, True]), (2.0, [True, True]), (3.0, [True, False])):
        for name, scale in buffers.items():
            wp.to_torch(getattr(data, f"_{name}")).fill_(scale * value)
        wp.launch(
            update_contact_sensor_kernel,
            dim=(2, 1, 1),
            inputs=[
                3,
                1,
                0.0,
                wp.array(mask_values, dtype=wp.bool, device="cpu"),
                data._net_forces_w,
                data._force_matrix_w,
                data._net_normal_forces_w,
                data._normal_force_matrix_w,
                data._net_friction_forces_w,
                data._friction_force_matrix_w,
                elapsed_since_update,
                data._net_forces_w_history,
                data._force_matrix_w_history,
                data._net_normal_forces_w_history,
                data._normal_force_matrix_w_history,
                data._net_friction_forces_w_history,
                data._friction_force_matrix_w_history,
                None,
                None,
                None,
                None,
            ],
            device="cpu",
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        histories = {name: getattr(data, f"{name}_history").torch for name in buffers}
        torch.testing.assert_close(data.net_forces_w.torch, torch.full((2, 1, 3), 3.0))
        torch.testing.assert_close(data.force_matrix_w.torch, torch.full((2, 1, 1, 3), 30.0))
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
    positions = wp.zeros((1, 2), dtype=wp.vec3f, device="cpu")

    wp.launch(
        copy_from_newton_kernel,
        dim=(1, 1, 2),
        inputs=[
            wp.array([True], dtype=wp.bool, device="cpu"),
            1,
            total_force,
            total_friction,
            force_matrix,
            friction_matrix,
            positions,
        ],
        outputs=[
            data._net_forces_w,
            data._net_normal_forces_w,
            data._force_matrix_w,
            data._normal_force_matrix_w,
            data._net_friction_forces_w,
            data._friction_force_matrix_w,
            data._contact_pos_w,
        ],
        device="cpu",
    )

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


# ===================================================================
# Selector patterns
# ===================================================================

_NS = DEFAULT_ENV_TEMPLATE.format("[^/]+")
"""The expansion of ``{ENV_REGEX_NS}``, as ``expand_env_regex_ns`` produces it."""

_LABELS = [
    "/World/envs/env_0/Robot/base",
    "/World/envs/env_0/Robot/LF_FOOT",
    "/World/envs/env_0/Robot/RF_FOOT",
    "/World/envs/env_0/Robot/R_index_distal",
    "/World/envs/env_0/Robot/Geometry/panda_link0",
    "/World/envs/env_1/Robot/LF_FOOT",
]

_SHAPE_LABELS = ["/World/envs/env_0/BoxA/geometry/mesh", "/World/envs/env_0/BoxB/mesh"]


def _select(expr, labels):
    """Labels Newton selects for ``expr``."""
    pattern = _compile_label_pattern(expr)
    return [labels[index] for index in match_labels(labels, pattern)]


def test_alternation_resolves():
    """A group selects its branches instead of matching literally."""
    assert _select(f"{_NS}/Robot/[^/]*R_(index|middle|pinky)_distal", _LABELS) == [
        "/World/envs/env_0/Robot/R_index_distal"
    ]


def test_segment_wildcard_does_not_cross_path_separators():
    """``[^/]*`` selects one segment, so nested links stay out; shape selectors carry no rule of their own."""
    selected = _select(f"{_NS}/Robot/[^/]*", _LABELS)

    assert "/World/envs/env_0/Robot/base" in selected
    assert "/World/envs/env_0/Robot/Geometry/panda_link0" not in selected
    assert _select(f"{_NS}/Box[^/]*", _SHAPE_LABELS) == []
    assert _select(f"{_NS}/Box[^/]*/.*", _SHAPE_LABELS) == _SHAPE_LABELS


def test_expression_list_selects_the_union():
    """A list of expressions selects everything any one of them matches."""
    feet = ["/World/envs/env_0/Robot/LF_FOOT", "/World/envs/env_0/Robot/RF_FOOT"]

    # A single-element list is the shape every config takes, and carries alternation of its own.
    assert _select([f"{_NS}/Robot/LF_FOOT|{_NS}/Robot/RF_FOOT"], _LABELS) == [
        *feet,
        "/World/envs/env_1/Robot/LF_FOOT",
    ]
    assert _select([f"{_NS}/Robot/base", f"{_NS}/Robot/LF_FOOT|{_NS}/Robot/RF_FOOT"], _LABELS) == [
        "/World/envs/env_0/Robot/base",
        *feet,
        "/World/envs/env_1/Robot/LF_FOOT",
    ]
