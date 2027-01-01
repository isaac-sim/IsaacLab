# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test the near clipping plane of the Newton renderer."""

import pytest
import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass

pytestmark = [pytest.mark.integration, pytest.mark.rendering]

CAMERA_HEIGHT = 1.0


@configclass
class BoxBelowCameraSceneCfg(InteractiveSceneCfg):
    """A camera that looks down at the ground, 5 cm above the top of a floating box."""

    ground = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane")
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.1, 0.1, 0.1),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=0.1),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, CAMERA_HEIGHT - 0.1)),
    )
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, CAMERA_HEIGHT), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
        width=16,
        height=16,
        data_types=["distance_to_image_plane", "distance_to_camera"],
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.2, 20.0)),
        renderer_cfg=NewtonWarpRendererCfg(),
    )


@pytest.mark.parametrize("near, expected_depth", [(0.2, CAMERA_HEIGHT), (0.01, 0.05)])
def test_near_plane_hides_closer_geometry_and_keeps_depth(near: float, expected_depth: float):
    """Geometry before the near plane is not seen, and the depth behind it is measured from the camera."""
    sim_cfg = sim_utils.SimulationCfg(
        gravity=(0.0, 0.0, 0.0), physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), num_substeps=1)
    )
    scene_cfg = BoxBelowCameraSceneCfg(num_envs=2, env_spacing=5.0)
    scene_cfg.camera.spawn.clipping_range = (near, 20.0)
    with sim_utils.build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(scene_cfg, sim)
        sim.reset()
        scene.update(sim.get_physics_dt())
        camera = scene["camera"]
        output = camera.data.output
        planar = output["distance_to_image_plane"].torch[..., 0]
        distance = output["distance_to_camera"].torch[..., 0]

        torch.testing.assert_close(planar[:, 7:9, 7:9], torch.full((2, 2, 2), expected_depth, device=planar.device))

        intrinsics = camera.data.intrinsic_matrices.torch[0]
        pixels = torch.arange(16, device=planar.device) + 0.5
        x, y = (pixels - intrinsics[0, 2]) / intrinsics[0, 0], (pixels - intrinsics[1, 2]) / intrinsics[1, 1]
        ray_length = torch.sqrt(1.0 + x[None, :] ** 2 + y[:, None] ** 2)
        torch.testing.assert_close(distance, planar * ray_length, rtol=1.0e-4, atol=1.0e-4)
