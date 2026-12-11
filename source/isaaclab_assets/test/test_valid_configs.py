# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.test.utils import launch_test_simulation
from isaaclab.utils import instantiate

launch_test_simulation(cfg=NewtonCfg())

import pytest

from pxr import UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import BamActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBase, AssetBaseCfg
from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices

import isaaclab_assets as lab_assets  # noqa: F401


@pytest.fixture(scope="module")
def registered_entities():
    registered_entities: dict[str, AssetBaseCfg] = {}
    for obj_name in dir(lab_assets):
        obj = getattr(lab_assets, obj_name)
        if isinstance(obj, AssetBaseCfg):
            registered_entities[obj_name] = obj
    print(">>> All registered entities:", list(registered_entities.keys()))
    return registered_entities


# config validity (USD paths, joint/body names, actuator patterns) does not depend on the device
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_asset_configs(registered_entities, device):
    """Check all registered asset configurations."""
    for asset_name, entity_cfg in registered_entities.items():
        uses_bam = (
            isinstance(entity_cfg, ArticulationCfg)
            and isinstance(entity_cfg.actuators, dict)
            and any(isinstance(actuator, BamActuatorCfg) for actuator in entity_cfg.actuators.values())
        )
        sim_cfg = SimulationCfg(
            device=device, use_newton_actuators=uses_bam, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())
        )
        with build_simulation_context(device=device, auto_add_lighting=True, sim_cfg=sim_cfg) as sim:
            sim._app_control_on_stop_handle = None
            print(f">>> Testing entity {asset_name} on device {device}")
            sim_utils.create_prim("/World/Env_0", "Xform")
            entity_cfg.prim_path = "/World/Env_[^/]*/asset"
            entity: AssetBase = instantiate(entity_cfg, sim)  # type: ignore
            # Newton's CoACD convex decomposition takes ~9 min for AGIBOT_A2D; config validity does not depend on it
            for prim in sim.stage.Traverse():
                approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr()
                if approximation and approximation.Get() == UsdPhysics.Tokens.convexDecomposition:
                    approximation.Set(UsdPhysics.Tokens.convexHull)
            clone_plan_from_env_0(CloneCfg(clone_template="/World/Env_{}"), [entity_cfg], 1, 1.0)
            replicate(sim.get_clone_plan())

            sim.reset()

            assert entity.is_initialized
