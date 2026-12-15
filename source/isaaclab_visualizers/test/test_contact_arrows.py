# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the contact arrows both viewers draw from a scene's contact sensors."""

from types import SimpleNamespace

import torch
from isaaclab_visualizers.contact_arrows import CONTACT_ARROW_LENGTH, contact_sensor_arrows


def _sensor(forces: torch.Tensor, positions: torch.Tensor, threshold: float = 1.0):
    data = SimpleNamespace(
        net_normal_forces_w=SimpleNamespace(torch=forces),
        pos_w=SimpleNamespace(torch=positions),
        contact_pos_w=None,
        normal_force_matrix_w=None,
    )
    return SimpleNamespace(data=data, cfg=SimpleNamespace(force_threshold=threshold))


def test_arrows_start_at_bodies_in_contact_and_point_along_the_force():
    forces = torch.tensor([[[0.0, 0.0, 5.0], [0.0, 0.0, 0.1]], [[0.0, 3.0, 0.0], [0.0, 0.0, 0.0]]])
    positions = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    starts, ends = contact_sensor_arrows([_sensor(forces, positions)], None, "physx")
    assert torch.equal(starts, positions[[0, 1], [0, 0]])
    assert torch.allclose(ends - starts, torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) * CONTACT_ARROW_LENGTH)
