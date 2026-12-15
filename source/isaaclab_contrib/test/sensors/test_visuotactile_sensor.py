# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Regression tests for partial updates of tactile sensor data."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
import trimesh
import warp as wp

from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.utils.math import quat_apply

from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor import VisuoTactileSensor
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor_cfg import VisuoTactileSensorCfg
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor_data import VisuoTactileSensorData


def _make_sensor(cfg: VisuoTactileSensorCfg, num_envs: int) -> VisuoTactileSensor:
    """Use the real sampling clock with deterministic contact and camera inputs."""
    sensor = VisuoTactileSensor.__new__(VisuoTactileSensor)
    sensor._camera_sensor = None
    sensor._contact_object_body_view = None
    sensor.cfg = cfg
    sensor._is_initialized = True
    sensor._num_envs = num_envs
    sensor._device = "cpu"
    sensor._sim_physics_dt = 0.05
    sensor._ALL_ENV_MASK = wp.ones(num_envs, dtype=wp.bool, device="cpu")
    sensor._reset_mask = wp.zeros_like(sensor._ALL_ENV_MASK)
    sensor._create_timing_buffers()
    sensor._data = VisuoTactileSensorData()
    return sensor


def test_tactile_normal_follows_pad_face():
    """The GelSight pad is thin along local Y. Its normal channel must be perpendicular to the sampled grid."""
    cfg = VisuoTactileSensorCfg(
        prim_path="/Pad/cam", tactile_array_size=(2, 2), enable_camera_tactile=False, enable_force_field=True
    )
    sensor = _make_sensor(cfg, num_envs=1)
    stage = Usd.Stage.CreateInMemory()
    pad = stage.DefinePrim("/Pad", "Xform")
    mesh = UsdGeom.Mesh.Define(stage, "/Pad/Visual")
    # The broad contact face lies at -Y. Taper the back so the two sides are distinguishable.
    shape = trimesh.creation.box(extents=(0.04, 0.002, 0.03))
    shape.vertices[shape.vertices[:, 1] > 0, 0] *= 0.5
    mesh.CreatePointsAttr(shape.vertices.tolist())
    mesh.CreateFaceVertexIndicesAttr(shape.faces.flatten().tolist())
    with (
        patch.object(sim_utils, "resolve_matching_prims_from_source", return_value=[[pad]]),
        patch.object(sim_utils, "get_first_matching_child_prim", return_value=mesh.GetPrim()),
    ):
        sensor._generate_tactile_points([2, 2], margin=0.001, visualize=False)

    sensor._initialize_force_field_buffers()
    # The finger is mounted at -90 degrees around X, with the contact face pointing up.
    half_sqrt = 0.5**0.5
    pose = torch.tensor([[-half_sqrt, 0.0, 0.0, half_sqrt]])
    sensor._transform_tactile_points_to_world(torch.zeros(1, 3), pose, torch.tensor([True]))
    axis = torch.tensor([0.0, 0.0, 1.0]).expand(1, 4, 3)
    torch.testing.assert_close(quat_apply(sensor._data.tactile_points_quat_w, axis), -axis)


def test_partial_reset_refreshes_only_selected_contacts():
    """A lifted contact must clear on reset while other environments keep their last sample."""
    sensor = _make_sensor(VisuoTactileSensorCfg(enable_camera_tactile=False, enable_force_field=True), num_envs=2)
    sensor.num_tactile_points = 1
    sensor._tactile_pos_local = torch.zeros(1, 3)
    sensor._tactile_quat_local = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
    rest = torch.zeros(2, 6)
    sliding = rest.clone()
    sliding[:, 0] = 1.0
    sdf = torch.tensor([[[0.0, 0.0, 1.0, -0.01]]]).repeat(2, 1, 1)
    sensor._backend_manager = SimpleNamespace(update_kinematics=lambda: None)
    sensor._elastomer_com_b = torch.zeros(2, 3)
    sensor._contact_object_com_b = torch.zeros(2, 3)

    class BodyView:
        def __init__(self, velocity):
            self.fields = {"rigid_body_pose": pose, "rigid_body_velocity": velocity}

        def read_into(self, name, dst):
            wp.to_torch(dst).copy_(self.fields[name])

    sdf_calls = 0

    def evaluate_sdf_shapes(points, out, *, pattern):
        nonlocal sdf_calls
        sdf_calls += 1
        wp.to_torch(out).copy_(sdf)

    sensor._elastomer_body_view = BodyView(sliding)
    sensor._contact_object_body_view = BodyView(rest)
    sensor._sdf_pattern = "/World/Object"
    sensor._physx = SimpleNamespace(evaluate_sdf_shapes=evaluate_sdf_shapes)
    sensor._initialize_force_field_buffers()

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

    # A positive step shorter than the sampling period must not trigger a full-batch query.
    sensor.cfg.update_period = 0.1
    sdf_calls = 0

    sensor.update(0.05, force_recompute=True)
    assert sdf_calls == 0
    sensor.update(0.05, force_recompute=True)
    assert sdf_calls == 1

    # An empty reset must not query the SDF or require an initial camera render.
    sensor.cfg.enable_camera_tactile = True
    sensor._nominal_tactile = None
    sensor.reset(env_mask=wp.zeros(2, dtype=wp.bool, device="cpu"))
    assert torch.all(sensor.data.penetration_depth == 0)
    assert sdf_calls == 1


def test_tactile_depth_uses_elapsed_time_between_samples():
    """A camera with depth increasing by one metre per second must follow the tactile sampling period."""
    cfg = VisuoTactileSensorCfg(enable_camera_tactile=True, enable_force_field=False, update_period=0.1)
    sensor = _make_sensor(cfg, num_envs=1)
    depth = torch.zeros(1, 1, 1, 1)
    sensor._data.tactile_depth_image = torch.zeros_like(depth)
    sensor._data.tactile_rgb_image = torch.zeros(1, 1, 1, 3)
    sensor._nominal_tactile = {"depth": depth.clone()}
    camera = SimpleNamespace(
        update=depth.add_, data=SimpleNamespace(output={"depth": depth}), reset=lambda **kwargs: None
    )
    sensor._tactile_rgb_render = SimpleNamespace(render=lambda diff: diff.unsqueeze(-1).expand(-1, -1, -1, 3))

    with patch.object(sensor, "_camera_sensor", camera):
        sensor.reset()
        for expected in (0.05, 0.05, 0.15):
            sensor.update(0.05)
            torch.testing.assert_close(sensor.data.tactile_depth_image, torch.full_like(depth, expected))
