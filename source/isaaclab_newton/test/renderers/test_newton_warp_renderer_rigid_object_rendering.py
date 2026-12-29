# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton Warp adapter for the shared rigid-object rendering contract."""

import sys
from pathlib import Path

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(cfg=NewtonCfg())

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer

from isaaclab.sensors.camera.camera_data import CameraData
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils.warp import ProxyArray

_CONTRACT_DIR = Path(__file__).resolve().parents[3] / "isaaclab" / "test" / "renderers"
if str(_CONTRACT_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTRACT_DIR))

from rigid_object_rendering_contract import (  # noqa: E402
    RigidObjectRenderingBackend,
    run_rigid_object_scale_and_pose_rendering_contract,
)

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.isaacsim_ci]


def test_kinematic_rigid_object_scale_and_pose_are_rendered() -> None:
    """Kinematic Newton transforms and root scale must reach two Newton Warp cameras sharing one renderer."""
    sim_cfg = SimulationCfg(device="cuda:0", gravity=(0.0, 0.0, 0.0), physics=NewtonCfg(solver_cfg=MJWarpSolverCfg()))
    run_rigid_object_scale_and_pose_rendering_contract(
        RigidObjectRenderingBackend(
            name="newton_warp (Newton)",
            simulation_context_factory=lambda: build_simulation_context(sim_cfg=sim_cfg),
            renderer_cfg=NewtonWarpRendererCfg(),
            with_second_camera=True,
        )
    )


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_intrinsic_updates_preserve_shared_ray_storage(device):
    """Uniform updates reuse the ray field; nonuniform calibration fails without changing rays."""
    data = NewtonWarpRenderer.RenderData.__new__(NewtonWarpRenderer.RenderData)
    data.device = wp.get_device(device)
    data._distortion = None
    data.width, data.height = 16, 8
    data._intrinsic_status = wp.zeros(1, dtype=wp.int32, device=device)
    data.camera_rays = None
    data.near_clip = None
    renderer = NewtonWarpRenderer.__new__(NewtonWarpRenderer)
    renderer._camera_render_data = {"/Render/Camera": data}
    matrix = np.array([[20.0, 0, 8], [0, 20.0, 4], [0, 0, 1]], dtype=np.float32)
    camera = CameraData()
    camera.create_buffers(2, device)
    matrices = camera.intrinsic_matrices
    frame = ProxyArray(wp.zeros(2, dtype=wp.int64, device=device))
    parameters = ProxyArray(wp.empty((5, 2), dtype=wp.float32, device=device))
    wrong_dtype = ProxyArray(wp.zeros(1, dtype=wp.mat33d, device=device))
    with pytest.raises(RuntimeError, match="dtype"):
        renderer.update_sensor_intrinsics("/Render/Camera", wrong_dtype, parameters)
    assert data.camera_rays is None
    off_device = ProxyArray(wp.array([matrix], dtype=wp.mat33f, device="cpu"))
    with pytest.raises(ValueError, match="device"):
        renderer.update_sensor_intrinsics("/Render/Camera", off_device, parameters)
    assert data.camera_rays is None
    # A calibration change can precede the first capture and must still validate every view.
    different = np.stack([matrix, matrix])
    different[1, 0, 0] *= 0.5
    matrices.warp.assign(different)
    with pytest.raises(ValueError, match="identical camera intrinsics"):
        renderer.update_sensor_intrinsics("/Render/Camera", matrices, parameters)
    with pytest.raises(ValueError, match="identical camera intrinsics"):
        renderer.prepare_capture("/Render/Camera", camera, frame)
    assert data.camera_rays is None
    matrices.warp.assign(np.stack([matrix, matrix]))
    renderer.prepare_capture("/Render/Camera", camera, frame)
    pointer = data.camera_rays.ptr
    before = data.camera_rays.numpy().copy()
    matrix[0, 0] *= 0.5
    matrices.warp.assign(np.stack([matrix, matrix]))
    renderer.update_sensor_intrinsics("/Render/Camera", matrices, parameters)
    after = data.camera_rays.numpy().copy()
    assert data.camera_rays.ptr == pointer
    assert not np.array_equal(before, after)
    different = np.stack([matrix, matrix])
    different[1, 0, 0] *= 0.5
    matrices.warp.assign(different)
    with pytest.raises(ValueError, match="identical camera intrinsics"):
        renderer.update_sensor_intrinsics("/Render/Camera", matrices, parameters)
    np.testing.assert_array_equal(data.camera_rays.numpy(), after)
    matrices.warp.assign(np.stack([matrix, matrix]))
    data.camera_rays.zero_()  # Custom rays must survive subsequent captures.
    renderer.prepare_capture("/Render/Camera", camera, frame)
    assert not data.camera_rays.numpy().any()
