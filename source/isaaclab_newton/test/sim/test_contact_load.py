# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests that light bodies keep their shape under load with the contact settings chosen for it."""

from __future__ import annotations

import pytest
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sim.schemas import mujoco_collision_cfg_for_load, predict_contact_depth

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

THICKNESS = 0.03
FORCE = 15.0


def _block(name: str, x: float, z: float, height: float, mass: float, contact: list) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, height),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(), *contact],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, 0.0, z)),
    )


def _light(name: str, x: float, mass: float, contact: list) -> RigidObjectCfg:
    return _block(name, x, THICKNESS / 2, THICKNESS, mass, contact)


def _load(name: str, x: float) -> RigidObjectCfg:
    return _block(name, x, THICKNESS + 0.03, 0.06, FORCE / 9.81, [])


@configclass
class LoadedBlocksCfg(InteractiveSceneCfg):
    """Light blocks on the ground, each under a block that weighs 15 N."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light_12g = _light("Light12g", 0.0, 0.012, [])
    load_12g = _load("Load12g", 0.0)
    light_23g = _light("Light23g", 0.2, 0.023, [])
    load_23g = _load("Load23g", 0.2)
    light_matched = _light("LightMatched", 0.4, 0.0023, [mujoco_collision_cfg_for_load(0.0023, FORCE, 0.0008)])
    load_matched = _load("LoadMatched", 0.4)


@pytest.mark.parametrize("device", test_devices(DeviceScope.ALL))
@pytest.mark.parametrize("use_mujoco_contacts", [False, True])
def test_depth_under_load(device: str, use_mujoco_contacts: bool) -> None:
    """Default contacts sink as deep as predicted, and matched ones hold a few grams under 15 N."""
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            use_mujoco_contacts=use_mujoco_contacts,
            cone="elliptic",
            impratio=10.0,
            integrator="implicitfast",
            njmax=300,
            nconmax=100,
        ),
        collision_cfg=None if use_mujoco_contacts else NewtonCollisionPipelineCfg(),
    )
    with build_simulation_context(sim_cfg=SimulationCfg(dt=1.0 / 240.0, device=device, physics=physics)) as sim:
        scene = InteractiveScene(LoadedBlocksCfg(num_envs=1, env_spacing=1.0), sim)
        sim.reset()
        for _ in range(240):
            sim.step(visualize=False)
            scene.update(sim.get_physics_dt())
        depth = {
            name: THICKNESS / 2 - scene[name].data.root_pos_w.torch[0, 2].item()
            for name in ("light_12g", "light_23g", "light_matched")
        }
    assert depth["light_12g"] == pytest.approx(predict_contact_depth(0.012, FORCE), rel=0.05)
    assert depth["light_23g"] == pytest.approx(predict_contact_depth(0.023, FORCE), rel=0.05)
    assert depth["light_matched"] == pytest.approx(0.0008, abs=0.0002)


def test_contact_settings_keep_the_default_for_heavy_bodies_and_reject_impossible_ones() -> None:
    """Settings never soften a contact, and a depth that MuJoCo cannot reach is an error."""
    assert mujoco_collision_cfg_for_load(1.0, 15.0, 0.001).solimp[1] == 0.95
    with pytest.raises(ValueError, match="sinks at least"):
        mujoco_collision_cfg_for_load(1.0e-5, 100.0, 0.0001)
    with pytest.raises(ValueError, match="positive"):
        mujoco_collision_cfg_for_load(0.0, 15.0, 0.001)
