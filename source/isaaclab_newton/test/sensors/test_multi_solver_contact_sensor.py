# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the contact sensor that reports the force each solver of a coupled solver puts on bodies."""

import pytest
import torch
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonCfg,
    SteelSolverCfg,
    VBDSolverCfg,
    XPBDSolverCfg,
)
from isaaclab_newton.physics.coupling import CouplerAdmmCfg, CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sensors import MultiSolverContactSensorCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg
from newton.solvers.experimental.coupled import SolverCoupledADMM

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, CableObjectCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.utils import configclass

BOX_MASS = 2.0
GRAVITY = 9.81


@configclass
class _BoxSceneCfg(InteractiveSceneCfg):
    """A box with a multi-solver contact sensor, over a ground plane."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 0.1),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=BOX_MASS),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),
    )
    contact = MultiSolverContactSensorCfg(prim_path="{ENV_REGEX_NS}/Box", history_length=1, track_air_time=True)


@configclass
class _BoxOnSandSceneCfg(_BoxSceneCfg):
    """The box falls onto a bed of MPM sand."""

    sand = MPMObjectCfg(
        prim_path="{ENV_REGEX_NS}/Sand",
        spawn=MPMGridCfg(
            lower=(-0.4, -0.4, 0.0),
            upper=(0.4, 0.4, 0.2),
            voxel_size=0.05,
            material=MPMParticleMaterialCfg(density=1500.0, friction=0.7),
            visible=False,
        ),
    )


@configclass
class _BoxOnCableSceneCfg(_BoxSceneCfg):
    """The box falls onto a VBD cable that lies on the ground in a U shape."""

    cable = CableObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cable",
        spawn=CableCfg(
            positions=((-0.1, -0.1, 0.0), (0.1, -0.1, 0.0), (0.1, 0.1, 0.0), (-0.1, 0.1, 0.0)),
            physics_material=CableMaterialCfg(
                thickness=0.04, density=500.0, stretch_stiffness=1.0e5, bend_stiffness=1.0e3
            ),
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
        ),
        init_state=CableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.02)),
    )


def _coupled_sim_cfg(material_entry: CouplerEntryCfg, proxy: CouplerProxyMappingCfg) -> SimulationCfg:
    """Return a simulation in which MJWarp moves the box and ``material_entry`` sees it through ``proxy``."""
    solver_cfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="rigid",
                solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast"),
                bodies=["{ENV_REGEX_NS}/Box"],
            ),
            material_entry,
        ],
        proxies=[proxy],
        iterations=1,
    )
    return SimulationCfg(
        dt=1.0 / 120.0,
        device="cuda:0",
        gravity=(0.0, 0.0, -GRAVITY),
        physics=NewtonCfg(solver_cfg=solver_cfg, num_substeps=1, use_cuda_graph=False),
    )


def _material_cases() -> list:
    return [
        pytest.param(
            _BoxOnSandSceneCfg,
            CouplerEntryCfg(
                name="sand",
                solver_cfg=MPMSolverCfg(voxel_size=0.05),
                all_particles=True,
                include_static_shapes=True,
                in_place=True,
            ),
            CouplerProxyMappingCfg(
                source="rigid",
                destination="sand",
                bodies=["{ENV_REGEX_NS}/Box"],
                mode="staggered",
                collision_pipeline=None,
            ),
            id="mjwarp_mpm",
        ),
        pytest.param(
            _BoxOnCableSceneCfg,
            CouplerEntryCfg(
                name="cable",
                solver_cfg=VBDSolverCfg(iterations=10),
                bodies=["{ENV_REGEX_NS}/Cable"],
                include_static_shapes=True,
            ),
            CouplerProxyMappingCfg(source="rigid", destination="cable", bodies=["{ENV_REGEX_NS}/Box"]),
            id="mjwarp_vbd",
        ),
    ]


@pytest.mark.parametrize("scene_cfg_type, material_entry, proxy", _material_cases())
def test_sensor_reports_a_box_landing_on_a_material(scene_cfg_type, material_entry, proxy):
    """The sensor reads no force while the box falls and an upward force once the material stops it."""
    with build_simulation_context(sim_cfg=_coupled_sim_cfg(material_entry, proxy)) as sim:
        scene = InteractiveScene(scene_cfg_type(num_envs=2, env_spacing=2.0, lazy_sensor_update=False), sim)
        sim.reset()
        scene.reset()

        sensor = scene["contact"]
        forces = []
        contact_times = []
        for _ in range(120):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.cfg.dt)
            forces.append(sensor.data.net_forces_w.torch[:, 0].clone())
            contact_times.append(sensor.data.current_contact_time.torch[:, 0].clone())
            torch.testing.assert_close(sensor.data.net_normal_forces_w.torch, sensor.data.net_forces_w.torch)
            torch.testing.assert_close(sensor.data.solver_forces_w.torch.sum(dim=2), sensor.data.net_forces_w.torch)
        forces = torch.stack(forces)
        contact_times = torch.stack(contact_times)

        assert torch.all(forces[0] == 0.0)
        assert torch.all(contact_times[0] == 0.0)
        assert torch.all(forces[..., 2].amax(dim=0) > BOX_MASS * GRAVITY)
        assert torch.all(contact_times.amax(dim=0) > 0.0)
        if scene_cfg_type is _BoxOnSandSceneCfg:
            # the sand carries the box, so the force settles at the box's weight
            weight = torch.tensor([0.0, 0.0, BOX_MASS * GRAVITY], device=sim.device).expand(2, 3)
            torch.testing.assert_close(forces[-40:].mean(dim=0), weight, rtol=0.0, atol=0.05 * BOX_MASS * GRAVITY)
            # all of it comes from the sand's solver
            assert sensor.solver_names == ["rigid", "sand"]
            torch.testing.assert_close(sensor.data.solver_forces_w.torch[:, 0, 1], sensor.data.net_forces_w.torch[:, 0])


@configclass
class _BoxBesideSandSceneCfg(_BoxOnSandSceneCfg):
    """The box falls onto the rigid ground, away from the sand of its environment."""

    box = _BoxSceneCfg().box.replace(init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 0.3)))


@pytest.mark.parametrize(
    "rigid_solver_cfg",
    [None, MJWarpSolverCfg(), XPBDSolverCfg(), VBDSolverCfg(), SteelSolverCfg()],
    ids=["mjwarp", "mjwarp_native_contact_detection", "xpbd", "vbd", "steel"],
)
def test_sensor_reports_a_box_landing_on_rigid_ground(rigid_solver_cfg):
    """The sensor reads the box's weight from the contacts of the box's source solver when no sand is under it."""
    _, material_entry, proxy = _material_cases()[0].values
    sim_cfg = _coupled_sim_cfg(material_entry, proxy)
    if rigid_solver_cfg is not None:
        sim_cfg.physics.solver_cfg.entries[0].solver_cfg = rigid_solver_cfg
    # the box's entry, not the sand's, collides with the ground
    sim_cfg.physics.solver_cfg.entries[0].include_static_shapes = True
    sim_cfg.physics.solver_cfg.entries[1].include_static_shapes = False
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_BoxBesideSandSceneCfg(num_envs=2, env_spacing=6.0, lazy_sensor_update=False), sim)
        sim.reset()
        scene.reset()

        sensor = scene["contact"]
        forces = []
        for _ in range(240):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.cfg.dt)
            forces.append(sensor.data.net_forces_w.torch[:, 0].clone())
        forces = torch.stack(forces)

        assert torch.all(forces[0] == 0.0)
        weight = torch.tensor([0.0, 0.0, BOX_MASS * GRAVITY], device=sim.device).expand(2, 3)
        torch.testing.assert_close(forces[-40:].mean(dim=0), weight, rtol=0.0, atol=0.05 * BOX_MASS * GRAVITY)
        assert torch.all(sensor.data.current_contact_time.torch[:, 0] > 0.0)
        # all of it comes from the box's source solver
        torch.testing.assert_close(sensor.data.solver_forces_w.torch[:, 0, 0], sensor.data.net_forces_w.torch[:, 0])
        assert torch.all(sensor.data.solver_forces_w.torch[:, 0, 1] == 0.0)


@configclass
class _TwoBoxesOnSandSceneCfg(InteractiveSceneCfg):
    """A light and a heavy box under one multi-solver contact sensor, over a bed of MPM sand."""

    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    light = _BoxSceneCfg().box.replace(
        prim_path="{ENV_REGEX_NS}/Box_light", init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.2, 0.0, 0.3))
    )
    heavy = _BoxSceneCfg().box.replace(
        prim_path="{ENV_REGEX_NS}/Box_heavy", init_state=RigidObjectCfg.InitialStateCfg(pos=(0.2, 0.0, 0.3))
    )
    sand = _BoxOnSandSceneCfg().sand
    contact = MultiSolverContactSensorCfg(prim_path="{ENV_REGEX_NS}/Box_.*", history_length=1)


def test_sensor_reports_each_body_it_covers():
    """One sensor over two boxes reads each box's own weight, in the order of its body names."""
    _, material_entry, proxy = _material_cases()[0].values
    proxy.bodies = ["{ENV_REGEX_NS}/Box_.*"]
    sim_cfg = _coupled_sim_cfg(material_entry, proxy)
    sim_cfg.physics.solver_cfg.entries[0].bodies = ["{ENV_REGEX_NS}/Box_.*"]
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene_cfg = _TwoBoxesOnSandSceneCfg(num_envs=2, env_spacing=2.0, lazy_sensor_update=False)
        scene_cfg.heavy.spawn.mass_props.mass = 2.0 * BOX_MASS
        scene = InteractiveScene(scene_cfg, sim)
        sim.reset()
        scene.reset()

        sensor = scene["contact"]
        forces = []
        for _ in range(120):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.cfg.dt)
            forces.append(sensor.data.net_forces_w.torch[..., 2].clone())
        force = torch.stack(forces)[-40:].mean(dim=0)

        masses = {"Box_light": BOX_MASS, "Box_heavy": 2.0 * BOX_MASS}
        weights = torch.tensor([masses[name] * GRAVITY for name in sensor.body_names], device=sim.device).expand(2, 2)
        torch.testing.assert_close(force, weights, rtol=0.05, atol=0.0)


@pytest.mark.skipif(
    not hasattr(SolverCoupledADMM, "get_coupling_body_wrenches"),
    reason="The installed Newton does not report the coupling wrenches of an ADMM coupler.",
)
def test_sensor_reports_a_box_landing_on_a_cable_under_admm():
    """Under an ADMM coupler the sensor reads the contact force between the box and the VBD cable."""
    sim_cfg = _coupled_sim_cfg(*_material_cases()[1].values[1:])
    proxy_cfg = sim_cfg.physics.solver_cfg
    sim_cfg.physics.solver_cfg = CouplerAdmmCfg(entries=proxy_cfg.entries, contact_pairs=[("rigid", "cable")], rho=20.0)
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(_BoxOnCableSceneCfg(num_envs=2, env_spacing=2.0, lazy_sensor_update=False), sim)
        sim.reset()
        scene.reset()

        sensor = scene["contact"]
        forces = []
        for _ in range(120):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim.cfg.dt)
            forces.append(sensor.data.net_forces_w.torch[:, 0].clone())
        forces = torch.stack(forces)

        assert torch.all(forces[0] == 0.0)
        assert torch.all(forces[..., 2].amax(dim=0) > BOX_MASS * GRAVITY)
