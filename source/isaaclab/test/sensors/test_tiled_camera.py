# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

"""Tests for the deprecated TiledCamera / TiledCameraCfg aliases.

TiledCamera is now a thin subclass of Camera that emits a DeprecationWarning.
All substantive Camera tests live in ``test_camera.py``. This file only verifies
that the deprecation mechanism works correctly and that TiledCamera remains an
initializable Camera alias.
"""

import random
import warnings

import numpy as np
import pytest
import torch

from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import Camera, CameraCfg, TiledCamera, TiledCameraCfg
from isaaclab.test.utils import DeviceScope, launch_test_simulation, test_devices
from isaaclab.utils import configclass

pytest.importorskip("ovphysx")
pytest.importorskip("ovrtx")
from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402
from isaaclab_ov.renderers import OVRTXRendererCfg  # noqa: E402

launch_test_simulation(cfg={"physics": OvPhysxCfg(), "renderer": OVRTXRendererCfg()})

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.ov]


@configclass
class _CameraSceneCfg(InteractiveSceneCfg):
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
    )


@pytest.fixture(scope="function")
def setup_camera(device) -> tuple[sim_utils.SimulationContext, CameraCfg, float]:
    """Fixture to set up and tear down the camera simulation environment."""
    camera_cfg = CameraCfg(
        height=128,
        width=256,
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 4.0), rot=(0.0, 1.0, 0.0, 0.0), convention="ros"),
        prim_path="/World/envs/env_0/Camera",
        update_period=0,
        data_types=["rgb", "distance_to_camera"],
        renderer_cfg=OVRTXRendererCfg(),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
        ),
    )
    # Create a new stage
    sim_utils.create_new_stage(set_current=True)
    # Simulation time-step
    dt = 0.01
    sim_cfg = sim_utils.SimulationCfg(dt=dt, device=device, physics=OvPhysxCfg())
    sim: sim_utils.SimulationContext = sim_utils.SimulationContext(sim_cfg)
    # populate scene and declare a 1-env ClonePlan via InteractiveScene for OVRTXRenderer
    _populate_scene()
    scene = InteractiveScene(_CameraSceneCfg(num_envs=1, env_spacing=2.0))
    yield sim, camera_cfg, dt
    # Teardown
    del scene
    sim.stop()
    sim.clear_instance()


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
@pytest.mark.isaacsim_ci
def test_tiled_camera_deprecation_warning(setup_camera, device):
    """TiledCamera instantiation emits a DeprecationWarning and yields a working Camera."""
    sim, camera_cfg, dt = setup_camera
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        camera = TiledCamera(camera_cfg)
        deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(deprecation_warnings) >= 1
        assert "TiledCamera is deprecated" in str(deprecation_warnings[0].message)
    assert isinstance(camera, Camera)
    # the alias must still run Camera initialization
    sim.reset()
    assert camera.is_initialized
    del camera


def test_tiled_camera_cfg_deprecation_warning():
    """TiledCameraCfg instantiation emits a DeprecationWarning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _cfg = TiledCameraCfg(
            height=128,
            width=256,
            prim_path="/World/Camera",
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
        )
        deprecation_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(deprecation_warnings) >= 1
        assert "TiledCameraCfg is deprecated" in str(deprecation_warnings[0].message)


"""
Helper functions.
"""


def _populate_scene():
    """Add prims to the scene."""
    # Ground-plane
    cfg = sim_utils.GroundPlaneCfg()
    cfg.func("/World/defaultGroundPlane", cfg)
    # Lights
    cfg = sim_utils.SphereLightCfg()
    cfg.func("/World/Light/GreySphere", cfg, translation=(4.5, 3.5, 10.0))
    cfg.func("/World/Light/WhiteSphere", cfg, translation=(-4.5, 3.5, 10.0))
    # Random objects
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    for i in range(10):
        # sample random position
        position = np.random.rand(3) - np.asarray([0.05, 0.05, -1.0])
        position *= np.asarray([1.5, 1.5, 0.5])
        # create prim
        prim_type = random.choice(["Cube", "Sphere", "Cylinder"])
        prim = sim_utils.create_prim(
            f"/World/Objects/Obj_{i:02d}",
            prim_type,
            translation=position,
            scale=(0.25, 0.25, 0.25),
            semantic_label=prim_type,
        )
        # cast to geom prim
        geom_prim = getattr(UsdGeom, prim_type)(prim)
        # set random color
        color = Gf.Vec3f(random.random(), random.random(), random.random())
        geom_prim.CreateDisplayColorAttr()
        geom_prim.GetDisplayColorAttr().Set([color])
        # add rigid body and collision properties using Isaac Lab schemas
        prim_path = f"/World/Objects/Obj_{i:02d}"
        sim_utils.apply_rigid_body_properties(prim_path, [sim_utils.UsdPhysicsRigidBodyCfg()], create_if_missing=True)
        sim_utils.apply_mass_properties(prim_path, [sim_utils.MassCfg(mass=5.0)], create_if_missing=True)
        sim_utils.apply_collision_properties(prim_path, [sim_utils.UsdPhysicsCollisionCfg()], create_if_missing=True)
