# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# ignore private usage of variables warning
# pyright: reportPrivateUsage=none

from isaaclab.test.utils import launch_test_simulation
from isaaclab.utils import instantiate, replace

launch_test_simulation()

import copy
import importlib
import pkgutil
from dataclasses import MISSING

import pytest
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import BamActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBase, AssetBaseCfg
from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices

import isaaclab_assets.robots
import isaaclab_assets.sensors


def _registered_entities() -> dict[str, AssetBaseCfg]:
    """Every asset configuration defined in the robots and sensors modules.

    The top-level ``isaaclab_assets`` exports are not the complete set: some configurations are exported
    only from their own module, so walk the modules directly.
    """
    entities: dict[str, AssetBaseCfg] = {}
    for package in (isaaclab_assets.robots, isaaclab_assets.sensors):
        for module_info in pkgutil.iter_modules(package.__path__):
            module = importlib.import_module(f"{package.__name__}.{module_info.name}")
            for name, value in vars(module).items():
                if isinstance(value, AssetBaseCfg) and not name.startswith("_"):
                    entities.setdefault(name, value)
    return entities


def _uses_bam(entity_cfg: AssetBaseCfg) -> bool:
    """BAM actuators run only on Newton MJWarp, which builds articulations from a clone plan."""
    return (
        isinstance(entity_cfg, ArticulationCfg)
        and isinstance(entity_cfg.actuators, dict)
        and any(isinstance(actuator, BamActuatorCfg) for actuator in entity_cfg.actuators.values())
    )


def _spawnable(cfg: AssetBaseCfg, prim_path: str, dt: float) -> AssetBaseCfg:
    """A copy of ``cfg`` at ``prim_path``, with actuator ``dt`` fields its task would set (e.g. thrusters) filled."""
    cfg = copy.deepcopy(cfg)
    cfg.prim_path = prim_path
    for actuator in (getattr(cfg, "actuators", None) or {}).values():
        if isinstance(getattr(actuator, "dt", None), type(MISSING)):  # deepcopy copies the sentinel
            actuator.dt = dt
    return cfg


# config validity (USD paths, joint/body names, actuator patterns) does not depend on the device
@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_asset_configs(device):
    """Every asset configuration spawns and initializes.

    All PhysX assets share one stage (one ``sim.reset()``); BAM assets need Newton and get one stage each.
    """
    entities = _registered_entities()
    assert {"ARL_ROBOT_1_CFG", "SO101_CFG"} <= entities.keys()
    bam = {name: cfg for name, cfg in entities.items() if _uses_bam(cfg)}
    physx = {name: cfg for name, cfg in entities.items() if name not in bam}

    # Isaac Lab actuators: Newton-native execution does not cover every actuator type (e.g. thrusters).
    sim_cfg = SimulationCfg(device=device, use_newton_actuators=False)
    with build_simulation_context(device=device, auto_add_lighting=True, sim_cfg=sim_cfg) as sim:
        sim._app_control_on_stop_handle = None
        spawned = {
            name: instantiate(_spawnable(cfg, f"/World/asset_{index}", sim.cfg.dt))
            for index, (name, cfg) in enumerate(physx.items())
        }
        sim.reset()
        assert [name for name, entity in spawned.items() if not entity.is_initialized] == []

    for name, cfg in bam.items():
        sim_cfg = SimulationCfg(
            device=device, use_newton_actuators=True, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())
        )
        with build_simulation_context(device=device, auto_add_lighting=True, sim_cfg=sim_cfg) as sim:
            sim._app_control_on_stop_handle = None
            sim_utils.create_prim("/World/Env_0", "Xform")
            cfg = replace(cfg, prim_path="/World/Env_[^/]*/asset")
            entity: AssetBase = instantiate(cfg)  # type: ignore
            clone_plan_from_env_0(CloneCfg(clone_template="/World/Env_{}"), [cfg], 1, 1.0)
            replicate(sim.get_clone_plan())
            sim.reset()
            assert entity.is_initialized, name
