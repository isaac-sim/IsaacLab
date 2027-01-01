# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the contact sensor that reports the force each solver of a coupled solver puts on bodies."""

import pytest
import torch
import warp as wp
from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonCfg,
    SteelSolverCfg,
    VBDSolverCfg,
    XPBDSolverCfg,
)
from isaaclab_newton.physics.coupling import (
    CouplerAdmmCfg,
    CouplerCfg,
    CouplerEntryCfg,
    CouplerProxyCfg,
    CouplerProxyMappingCfg,
)
from isaaclab_newton.sensors import MultiSolverContactSensorCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg
from newton.solvers.experimental.coupled import SolverCoupledADMM

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, CableObjectCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

pytestmark = pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))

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


@configclass
class _BoxBesideSandSceneCfg(_BoxOnSandSceneCfg):
    """The box falls onto the rigid ground, away from the sand of its environment."""

    other_contact = _BoxSceneCfg().contact
    box = _BoxSceneCfg().box.replace(init_state=RigidObjectCfg.InitialStateCfg(pos=(2.0, 0.0, 0.3)))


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
    contact = MultiSolverContactSensorCfg(prim_path="{ENV_REGEX_NS}/Box_.*", history_length=1, track_air_time=True)


def _sim_cfg(device: str, solver_cfg: CouplerCfg) -> SimulationCfg:
    return SimulationCfg(
        dt=1.0 / 120.0,
        device=device,
        gravity=(0.0, 0.0, -GRAVITY),
        physics=NewtonCfg(solver_cfg=solver_cfg, num_substeps=1, use_cuda_graph=False),
    )


def _sand_coupler(rigid: CouplerEntryCfg) -> CouplerProxyCfg:
    """Only one entry collides with the ground, depending on which material supports the box."""
    sand = CouplerEntryCfg(
        name="sand",
        solver_cfg=MPMSolverCfg(voxel_size=0.05),
        all_particles=True,
        include_static_shapes=not rigid.include_static_shapes,
        in_place=True,
    )
    proxy = CouplerProxyMappingCfg(
        source="rigid", destination="sand", bodies=rigid.bodies, mode="staggered", collision_pipeline=None
    )
    return CouplerProxyCfg(entries=[rigid, sand], proxies=[proxy])


def _drop_boxes(sim, scene, *, steps=120):
    """Record the force and contact time for each body from release through impact."""
    sim.reset()
    scene.reset()
    sensor = scene["contact"]
    forces, contact_times = [], []
    for _ in range(steps):
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.cfg.dt)
        forces.append(sensor.data.net_forces_w.torch.clone())
        contact_times.append(sensor.data.current_contact_time.torch.clone())
    return torch.stack(forces), torch.stack(contact_times)


@pytest.mark.parametrize(
    "rigid_solver_cfg",
    [
        MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast"),
        MJWarpSolverCfg(),
        XPBDSolverCfg(),
        VBDSolverCfg(),
        SteelSolverCfg(),
    ],
    ids=["mjwarp", "mjwarp_native_contact_detection", "xpbd", "vbd", "steel"],
)
def test_sensor_reports_a_box_landing_on_rigid_ground(device, rigid_solver_cfg):
    """Two sensors on the same solver must both see the box supported only by rigid ground."""
    rigid = CouplerEntryCfg(
        name="rigid", solver_cfg=rigid_solver_cfg, bodies=["{ENV_REGEX_NS}/Box"], include_static_shapes=True
    )
    with build_simulation_context(sim_cfg=_sim_cfg(device, _sand_coupler(rigid))) as sim:
        scene = InteractiveScene(_BoxBesideSandSceneCfg(num_envs=2, env_spacing=6.0, lazy_sensor_update=False), sim)
        forces, contact_times = _drop_boxes(sim, scene, steps=240)
        assert torch.all(forces[:15] == 0.0)
        assert torch.all(contact_times[:15] == 0.0)
        weight = torch.tensor([0.0, 0.0, BOX_MASS * GRAVITY], device=sim.device).expand(2, 1, 3)
        torch.testing.assert_close(forces[-40:].mean(dim=0), weight, rtol=0.0, atol=0.05 * BOX_MASS * GRAVITY)
        assert torch.all(contact_times[-1] > 0.0)
        torch.testing.assert_close(scene["other_contact"].data.net_forces_w.torch, forces[-1])
        solver_forces = scene["contact"].data.solver_forces_w.torch
        torch.testing.assert_close(solver_forces[:, :, 0], forces[-1])
        assert torch.all(solver_forces[:, :, 1] == 0.0)


def test_sensor_reports_each_body_it_covers(device):
    """One sensor over two boxes reads each box's own weight, in the order of its body names."""
    rigid = CouplerEntryCfg(
        name="rigid",
        solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast"),
        bodies=["{ENV_REGEX_NS}/Box_.*"],
    )
    with build_simulation_context(sim_cfg=_sim_cfg(device, _sand_coupler(rigid))) as sim:
        scene_cfg = _TwoBoxesOnSandSceneCfg(num_envs=2, env_spacing=2.0, lazy_sensor_update=False)
        scene_cfg.heavy.spawn.mass_props.mass = 2.0 * BOX_MASS
        scene = InteractiveScene(scene_cfg, sim)
        forces, contact_times = _drop_boxes(sim, scene)
        sensor = scene["contact"]
        assert sensor.solver_names == ["rigid", "sand"]
        assert torch.all(forces[:5] == 0.0)
        assert torch.all(contact_times[:5] == 0.0)
        assert torch.all(contact_times[-1] > 0.0)
        masses = {"Box_light": BOX_MASS, "Box_heavy": 2.0 * BOX_MASS}
        weights = torch.tensor([masses[name] * GRAVITY for name in sensor.body_names], device=device)
        assert torch.all(forces[..., 2].amax(dim=0) > weights)
        expected = torch.zeros_like(forces[-1])
        expected[..., 2] = weights
        torch.testing.assert_close(forces[-40:].mean(dim=0), expected, rtol=0.0, atol=0.05 * BOX_MASS * GRAVITY)
        torch.testing.assert_close(sensor.data.net_normal_forces_w.torch, forces[-1])
        torch.testing.assert_close(sensor.data.solver_forces_w.torch[:, :, 1], forces[-1])
        assert torch.all(sensor.data.solver_forces_w.torch[:, :, 0] == 0.0)


@pytest.mark.parametrize(
    "coupling",
    [
        "proxy",
        pytest.param(
            "admm",
            marks=pytest.mark.skipif(
                not hasattr(SolverCoupledADMM, "get_coupling_body_wrenches"),
                reason="The installed Newton does not report the coupling wrenches of an ADMM coupler.",
            ),
        ),
    ],
)
def test_sensor_reports_a_box_landing_on_a_cable(device, coupling):
    """Both coupling methods report no force in free fall and upward force on impact."""
    entries = [
        CouplerEntryCfg(
            name="rigid",
            solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False, integrator="implicitfast"),
            bodies=["{ENV_REGEX_NS}/Box"],
        ),
        CouplerEntryCfg(
            name="cable",
            solver_cfg=VBDSolverCfg(iterations=10),
            bodies=["{ENV_REGEX_NS}/Cable"],
            include_static_shapes=True,
        ),
    ]
    if coupling == "admm":
        solver_cfg = CouplerAdmmCfg(entries=entries, contact_pairs=[("rigid", "cable")], rho=20.0)
    else:
        proxy = CouplerProxyMappingCfg(source="rigid", destination="cable", bodies=["{ENV_REGEX_NS}/Box"])
        solver_cfg = CouplerProxyCfg(entries=entries, proxies=[proxy])
    with build_simulation_context(sim_cfg=_sim_cfg(device, solver_cfg)) as sim:
        scene = InteractiveScene(_BoxOnCableSceneCfg(num_envs=2, env_spacing=2.0, lazy_sensor_update=False), sim)
        forces, contact_times = _drop_boxes(sim, scene)
        assert torch.all(forces[:15] == 0.0)
        assert torch.all(contact_times[:15] == 0.0)
        assert torch.all(forces[..., 2].amax(dim=0) > BOX_MASS * GRAVITY)
        assert torch.all(contact_times.amax(dim=0) > 0.0)
        # Debug arrows use the same body ordering as the measured forces.
        positions = wp.to_torch(scene["contact"].contact_view.sensing_transforms)[:, :3]
        torch.testing.assert_close(positions, scene["box"].data.root_pos_w.torch)
