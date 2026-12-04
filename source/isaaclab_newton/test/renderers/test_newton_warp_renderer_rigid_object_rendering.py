# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton Warp adapter for the shared rigid-object rendering contract."""

import sys
from pathlib import Path
from types import SimpleNamespace

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(enable_cameras=True)

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer, RenderData

from isaaclab.renderers import CameraRenderSpec
from isaaclab.sensors.camera import CameraCfg
from isaaclab.sim import build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices

_CONTRACT_DIR = Path(__file__).resolve().parents[3] / "isaaclab" / "test" / "renderers"
if str(_CONTRACT_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTRACT_DIR))

from rigid_object_rendering_contract import (  # noqa: E402
    RigidObjectRenderingBackend,
    run_rigid_object_scale_and_pose_rendering_contract,
)

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.isaacsim_ci]


def test_kinematic_rigid_object_scale_and_pose_are_rendered() -> None:
    """Kinematic PhysX transforms and root scale must reach two Newton Warp cameras sharing one renderer."""
    run_rigid_object_scale_and_pose_rendering_contract(
        RigidObjectRenderingBackend(
            name="newton_warp (PhysX)",
            simulation_context_factory=lambda: build_simulation_context(device="cuda:0", gravity_enabled=False),
            renderer_cfg=NewtonWarpRendererCfg(),
            with_second_camera=True,
        )
    )


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_intrinsic_updates_preserve_shared_ray_storage(device):
    """Uniform updates reuse the ray field; nonuniform calibration fails without changing rays."""
    spec = CameraRenderSpec(
        cfg=CameraCfg(prim_path="/World/env_.*/Camera", width=16, height=8, spawn=None),
        device=device,
        num_instances=2,
        view_count=2,
        camera_prim_paths=("/World/env_0/Camera", "/World/env_1/Camera"),
    )
    data = RenderData(SimpleNamespace(world_count=2, device=device), spec)
    renderer = NewtonWarpRenderer.__new__(NewtonWarpRenderer)
    renderer._camera_render_data = {"/Render/Camera": data}
    matrix = np.array([[20.0, 0, 8], [0, 20.0, 4], [0, 0, 1]], dtype=np.float32)
    matrices = wp.array([matrix, matrix], dtype=wp.mat33f, device=device)
    parameters = wp.empty((5, 2), dtype=wp.float32, device=device)
    renderer.update_camera_intrinsics("/Render/Camera", matrices, parameters)
    pointer = data.camera_rays.ptr
    before = data.camera_rays.numpy().copy()
    matrix[0, 0] *= 0.5
    matrices.assign(np.stack([matrix, matrix]))
    renderer.update_camera_intrinsics("/Render/Camera", matrices, parameters)
    after = data.camera_rays.numpy().copy()
    assert data.camera_rays.ptr == pointer
    assert not np.array_equal(before, after)
    different = np.stack([matrix, matrix])
    different[1, 0, 0] *= 0.5
    matrices.assign(different)
    with pytest.raises(ValueError, match="identical camera intrinsics"):
        renderer.update_camera_intrinsics("/Render/Camera", matrices, parameters)
    np.testing.assert_array_equal(data.camera_rays.numpy(), after)
