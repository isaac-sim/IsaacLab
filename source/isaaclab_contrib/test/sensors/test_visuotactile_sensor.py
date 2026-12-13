# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Regression tests for partial updates of tactile sensor data."""

from types import SimpleNamespace

import torch
import warp as wp

from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor import VisuoTactileSensor
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor_cfg import VisuoTactileSensorCfg
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor_data import VisuoTactileSensorData


def test_partial_reset_refreshes_only_selected_contacts():
    """A lifted contact must clear on reset while other environments keep their last sample."""
    # Use one tactile point per environment and deterministic body and SDF samples.
    sensor = VisuoTactileSensor.__new__(VisuoTactileSensor)
    sensor._camera_sensor = None
    sensor.cfg = VisuoTactileSensorCfg(enable_camera_tactile=False, enable_force_field=True)
    sensor._num_envs = 2
    sensor._device = "cpu"
    sensor._ALL_ENV_MASK = wp.ones(2, dtype=wp.bool, device="cpu")
    sensor._reset_mask = wp.zeros_like(sensor._ALL_ENV_MASK)
    sensor._create_timing_buffers()
    sensor._data = VisuoTactileSensorData()
    sensor.num_tactile_points = 1
    sensor._tactile_pos_local = torch.zeros(1, 3)
    sensor._tactile_quat_local = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    sensor._initialize_force_field_buffers()

    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
    rest = torch.zeros(2, 6)
    sliding = rest.clone()
    sliding[:, 0] = 1.0
    sdf = torch.tensor([[[0.0, 0.0, 1.0, -0.01]]]).repeat(2, 1, 1)
    sensor._backend_manager = SimpleNamespace(update_kinematics=lambda: None)
    sensor._elastomer_com_b = torch.zeros(2, 3)
    sensor._contact_object_com_b = torch.zeros(2, 3)
    sensor._elastomer_body_view = SimpleNamespace(
        get_transforms=lambda: wp.from_torch(pose), get_velocities=lambda: wp.from_torch(sliding)
    )
    sensor._contact_object_body_view = SimpleNamespace(
        get_transforms=lambda: wp.from_torch(pose), get_velocities=lambda: wp.from_torch(rest)
    )
    sensor._contact_object_sdf_view = SimpleNamespace(get_sdf_and_gradients=lambda points: wp.from_torch(sdf))

    sensor.reset()
    data = sensor.data
    torch.testing.assert_close(data.penetration_depth, torch.full((2, 1), 0.01))
    assert torch.all(data.tactile_normal_force > 0)
    assert torch.all(data.tactile_shear_force[..., 0] < 0)
    normal = data.tactile_normal_force.clone()
    shear = data.tactile_shear_force.clone()

    # Both samples change, but only the second environment is due. The mask takes priority over IDs.
    sdf[..., 3] = 0.01
    pose[:, 0] = 1.0
    sensor.reset(env_ids=[0], env_mask=wp.array([False, True], dtype=wp.bool, device="cpu"))
    data = sensor.data
    torch.testing.assert_close(data.penetration_depth, torch.tensor([[0.01], [0.0]]))
    torch.testing.assert_close(data.tactile_points_pos_w[:, 0, 0], torch.tensor([0.0, 1.0]))
    normal[1] = 0
    shear[1] = 0
    torch.testing.assert_close(data.tactile_normal_force, normal)
    torch.testing.assert_close(data.tactile_shear_force, shear)

    sensor.reset(env_ids=[0])
    assert torch.all(sensor.data.penetration_depth == 0)

    # An all-false mask must return early without touching camera nominal state or querying SDF.
    sdf_calls = 0

    def _fail_sdf(points):
        nonlocal sdf_calls
        sdf_calls += 1
        return wp.from_torch(sdf)

    sensor.cfg.enable_camera_tactile = True
    sensor._nominal_tactile = None
    sensor._contact_object_sdf_view = SimpleNamespace(get_sdf_and_gradients=_fail_sdf)
    sensor._update_buffers_impl(wp.zeros(2, dtype=wp.bool, device="cpu"))
    assert sdf_calls == 0
