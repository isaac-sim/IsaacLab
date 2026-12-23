# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests that light bodies keep their shape under load with the contact settings chosen for it."""

from __future__ import annotations

import math

import pytest
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sim.schemas import mujoco_collision_cfg_for_load, predict_contact_depth

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.sim.schemas import CollisionFragment
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

THICKNESS = 0.03
FORCE = 15.0
FRICTION = 1.2
MATERIAL = UsdPhysicsRigidBodyMaterialCfg(static_friction=FRICTION, dynamic_friction=FRICTION)


def _block(
    name: str, x: float, z: float, height: float, mass: float, fragments: tuple[CollisionFragment, ...] = ()
) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, height),
            rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg()],
            mass_props=sim_utils.MassCfg(mass=mass),
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(), *fragments],
            physics_material=MATERIAL,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, 0.0, z)),
    )


@configclass
class LoadedBlocksCfg(InteractiveSceneCfg):
    """Light blocks on the ground, each under a block that weighs 15 N."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(physics_material=MATERIAL))
    light_12g = _block("Light12g", 0.0, THICKNESS / 2, THICKNESS, 0.012)
    load_12g = _block("Load12g", 0.0, THICKNESS + 0.03, 0.06, FORCE / 9.81)
    light_23g = _block("Light23g", 0.2, THICKNESS / 2, THICKNESS, 0.023)
    load_23g = _block("Load23g", 0.2, THICKNESS + 0.03, 0.06, FORCE / 9.81)
    light_matched = _block("LightMatched", 0.4, THICKNESS / 2, THICKNESS, 0.0023)
    load_matched = _block("LoadMatched", 0.4, THICKNESS + 0.03, 0.06, FORCE / 9.81)


@pytest.mark.parametrize("device", test_devices(DeviceScope.ALL))
@pytest.mark.parametrize(
    ("use_mujoco_contacts", "cone", "impratio"), [(False, "elliptic", 10.0), (True, "pyramidal", 1.0)]
)
def test_depth_under_load(device: str, use_mujoco_contacts: bool, cone: str, impratio: float) -> None:
    """Default contacts sink as deep as predicted, and matched ones hold a few grams under 15 N."""
    solver = {"friction": FRICTION, "cone": cone, "impratio": impratio}
    scene_cfg = LoadedBlocksCfg(num_envs=1, env_spacing=1.0)
    scene_cfg.light_matched.spawn.collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(),
        mujoco_collision_cfg_for_load(0.0023, FORCE, 0.0008, **solver),
    ]
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            use_mujoco_contacts=use_mujoco_contacts,
            cone=cone,
            impratio=impratio,
            integrator="implicitfast",
            njmax=300,
            nconmax=100,
        ),
        collision_cfg=None if use_mujoco_contacts else NewtonCollisionPipelineCfg(),
    )
    with build_simulation_context(sim_cfg=SimulationCfg(dt=1.0 / 240.0, device=device, physics=physics)) as sim:
        scene = InteractiveScene(scene_cfg, sim)
        sim.reset()
        for _ in range(240):
            sim.step(visualize=False)
            scene.update(sim.get_physics_dt())
        depth = {
            name: THICKNESS / 2 - scene[name].data.root_pos_w.torch[0, 2].item()
            for name in ("light_12g", "light_23g", "light_matched")
        }
    assert depth["light_12g"] == pytest.approx(predict_contact_depth(0.012, FORCE, **solver), rel=0.05)
    assert depth["light_23g"] == pytest.approx(predict_contact_depth(0.023, FORCE, **solver), rel=0.05)
    assert depth["light_matched"] == pytest.approx(0.0008, abs=0.0002)


def test_heavy_bodies_keep_the_default_contact_settings() -> None:
    """A body that is heavy enough keeps its softness, its friction and its priority."""
    contact_cfg = mujoco_collision_cfg_for_load(1.0, FORCE, 0.001)
    assert contact_cfg.solimp is None
    assert contact_cfg.priority is None


def test_unreachable_depth_is_an_error() -> None:
    """MuJoCo's largest impedance limits the depth that contact settings can reach."""
    with pytest.raises(ValueError, match="sinks at least"):
        mujoco_collision_cfg_for_load(1.0e-5, 100.0, 0.0001)


@pytest.mark.parametrize(
    "arguments",
    [{"mass": 0.0}, {"mass": math.inf}, {"max_depth": math.nan}, {"friction": math.nan}, {"cone": "round"}],
)
def test_invalid_arguments_are_errors(arguments: dict[str, float | str]) -> None:
    """Invalid arguments do not silently select the default settings."""
    with pytest.raises(ValueError, match="must be"):
        mujoco_collision_cfg_for_load(**{"mass": 0.0023, "force": FORCE, "max_depth": 0.0008, **arguments})
