# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp

newton = pytest.importorskip("newton")

from isaaclab_newton.assets.mpm_object import MPMObject, MPMObjectCfg
from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
from isaaclab_newton.envs.mdp import MPMMaterialRangesCfg, randomize_mpm_material
from isaaclab_newton.physics import MPMSolverCfg, NewtonCfg, NewtonManager
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg
from newton.solvers import SolverImplicitMPM

from isaaclab.assets import RigidObjectCfg
from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, build_simulation_context
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass, validate


def test_mpm_object_initializes_from_interactive_scene():
    @configclass
    class MPMSceneCfg(InteractiveSceneCfg):
        media = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=MPMGridCfg(
                lower=(0.0, 0.0, 0.0),
                upper=(0.1, 0.1, 0.1),
                voxel_size=0.1,
                particle_placement="cell_center",
                visible=False,
            ),
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cuda:0",
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(solver_cfg=MPMSolverCfg(max_iterations=2, voxel_size=0.05), use_cuda_graph=False),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(MPMSceneCfg(num_envs=2, env_spacing=1.0), sim)
        sim.reset()

        media = scene["media"]
        assert isinstance(media, MPMObject)
        assert media.num_instances == 2
        assert media.particles_per_object == 1
        assert media.data.particle_pos_w.torch.shape == (2, 1, 3)
        # one particle per environment, and the scene holds no other particles
        assert media.particle_mask.numpy().tolist() == [True, True]
        assert not sim.get_scene_data_provider().get_geometry_points()

        # Cell-centered grids use the same particle volume at spawn and at runtime.
        density = media.data.particle_material("density").torch
        torch.testing.assert_close(density, torch.full_like(density, media.cfg.spawn.material.density))
        mask = torch.tensor([True, False], device=sim.device)
        media.set_material_mask(material={"density": density * 2}, env_mask=mask)
        expected = density.clone()
        expected[0] *= 2
        torch.testing.assert_close(media.data.particle_material("density").torch, expected)

        with pytest.raises(ValueError, match="device"):
            media.set_material_mask(material={"density": density, "friction": torch.ones(2, 1)}, env_mask=mask)
        torch.testing.assert_close(media.data.particle_material("density").torch, expected)

        env = SimpleNamespace(scene=scene, num_envs=2, device=sim.device)
        ranges = MPMMaterialRangesCfg(uniform={"friction": (0.75, 0.75)})
        params = {"asset_cfg": SceneEntityCfg("media"), "ranges": ranges}
        cfg = EventTermCfg(func=randomize_mpm_material, mode="reset", params=params)
        term = randomize_mpm_material(cfg, env)
        term(env, None, **cfg.params)  # Warm up sampling and scatter before delaying the producer.
        media.set_material_index(material={"friction": torch.zeros_like(density)})
        stream = torch.cuda.Stream(device=sim.device)
        stream.wait_stream(torch.cuda.current_stream(sim.device))
        with torch.cuda.stream(stream):
            # Delay the producer so a scatter on an unrelated stream would read stale samples.
            torch.cuda._sleep(30_000_000)
            term(env, None, **cfg.params)
        friction = media.data.particle_material("friction").torch
        torch.testing.assert_close(friction, torch.full_like(friction, 0.75))

        callback_count = len(sim.backend_manager._callbacks)
        for _ in range(2):
            old_data = media.data
            sim.reset()
            assert media.data is not old_data
            assert len(sim.backend_manager._callbacks) == callback_count

            default_state = media.data.default_particle_state_w.torch.clone()
            shifted_state = default_state[0:1].clone()
            shifted_state[..., 2] += 0.05

            media.write_particle_state_to_sim_index(
                shifted_state,
                env_ids=torch.tensor([0], device=sim.device, dtype=torch.int32),
            )
            torch.testing.assert_close(media.data.particle_state_w.torch[0:1], shifted_state)

            media.reset(env_ids=[0])
            torch.testing.assert_close(media.data.particle_state_w.torch[0], default_state[0])

            sim.step(visualize=False)
            scene.update(sim.cfg.dt)
            assert torch.all(media.data.particle_pos_w.torch[..., 2] < default_state[..., 2])


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_mpm_object_in_some_environments_only(device):
    """An object that only some environments hold maps environments to its instances and skips the others."""
    import isaaclab.sim as sim_utils

    @configclass
    class MPMSceneCfg(InteractiveSceneCfg):
        # Use the second half so environment and instance IDs differ.
        clone_cfg = CloneCfg(clone_combinations=[InclusionSet(assets=[]), InclusionSet(assets=["media"])])
        # Every Newton world needs an entity, including the rigid-only worlds.
        box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            spawn=sim_utils.CuboidCfg(
                size=(0.1, 0.1, 0.1),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            ),
        )
        media = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=MPMGridCfg(
                lower=(0.0, 0.0, 0.0),
                upper=(0.1, 0.1, 0.1),
                voxel_size=0.1,
                particle_placement="cell_center",
                visible=False,
            ),
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device=device,
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(solver_cfg=MPMSolverCfg(max_iterations=2, voxel_size=0.05), use_cuda_graph=False),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(MPMSceneCfg(num_envs=4, env_spacing=1.0), sim)
        sim.reset()

        media = scene["media"]
        assert media.num_instances == 2
        assert media.env_ids.tolist() == [2, 3]
        assert media.instance_ids().tolist() == [0, 1]
        assert media.instance_ids(torch.tensor([1, 3], device=sim.device)).tolist() == [1]

        default_state = media.data.default_particle_state_w.torch.clone()
        shifted_state = default_state.clone()
        shifted_state[..., 2] += 0.05
        media.write_particle_state_to_sim_index(shifted_state)

        # an environment without particles resets nothing
        media.reset(env_ids=[1])
        torch.testing.assert_close(media.data.particle_state_w.torch, shifted_state)
        media.reset(env_mask=wp.array([False, True, False, True], dtype=wp.bool, device=sim.device))
        torch.testing.assert_close(media.data.particle_state_w.torch[0], shifted_state[0])
        torch.testing.assert_close(media.data.particle_state_w.torch[1], default_state[1])


def test_mpm_solver_refreshes_kinematic_rigid_body_transforms():
    from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg  # noqa: PLC0415

    import isaaclab.sim as sim_utils  # noqa: PLC0415

    @configclass
    class MPMSceneCfg(InteractiveSceneCfg):
        collider = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/KinematicBox",
            spawn=sim_utils.CuboidCfg(
                size=(0.1, 0.1, 0.1),
                rigid_props=[
                    sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                    PhysxRigidBodyCfg(disable_gravity=True),
                ],
                collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2)),
        )
        media = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=MPMGridCfg(lower=(-0.05, -0.05, 0.3), upper=(0.05, 0.05, 0.4), voxel_size=0.05),
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 60.0,
        device="cuda:0",
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(solver_cfg=MPMSolverCfg(max_iterations=2, voxel_size=0.05), use_cuda_graph=False),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(MPMSceneCfg(num_envs=1, env_spacing=0.0), sim)
        sim.reset()

        collider = scene["collider"]
        angle = 0.5
        root_pose = torch.tensor(
            [[0.1, 0.0, 0.25, 0.0, math.sin(0.5 * angle), 0.0, math.cos(0.5 * angle)]],
            dtype=torch.float32,
            device=collider.device,
        )
        collider.write_root_link_pose_to_sim_index(root_pose=root_pose)
        sim.step(visualize=False)

        body_labels = list(sim.backend_manager.backend.model.body_label)
        body_idx = body_labels.index("/World/envs/env_0/KinematicBox")
        body_q = sim.backend_manager.backend.state_0.body_q.numpy()[body_idx]

        np.testing.assert_allclose(body_q, root_pose.detach().cpu().numpy()[0], rtol=1.0e-5, atol=1.0e-6)


def test_mpm_object_publishes_points_without_kit_visualizer():
    @configclass
    class MPMSceneCfg(InteractiveSceneCfg):
        media = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=MPMGridCfg(
                lower=(0.0, 0.0, 0.0),
                upper=(0.1, 0.1, 0.1),
                voxel_size=0.1,
                visual_color=(0.1, 0.2, 0.3),
            ),
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 120.0,
        device="cuda:0",
        gravity=(0.0, 0.0, -9.81),
        physics=NewtonCfg(solver_cfg=MPMSolverCfg(max_iterations=2, voxel_size=0.05), use_cuda_graph=False),
    )

    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(MPMSceneCfg(num_envs=2, env_spacing=1.0), sim)

        from pxr import UsdGeom  # noqa: PLC0415

        sim.reset()

        media = scene["media"]
        provider = sim.get_scene_data_provider()
        publication = provider.get_geometry_points()
        expected_paths = [f"/World/envs/env_{env_idx}/Sand/Particles" for env_idx in range(media.num_instances)]
        assert list(publication) == expected_paths

        points = UsdGeom.Points(media.stage.GetPrimAtPath(media.cfg.spawn.spawn_path + "/Particles"))
        assert points
        assert not points.GetResetXformStack()
        assert len(points.GetPointsAttr().Get()) == media.particles_per_object
        assert len(points.GetWidthsAttr().Get()) == media.particles_per_object
        assert tuple(points.GetDisplayColorAttr().Get()[0]) == pytest.approx((0.1, 0.2, 0.3))

        before = np.stack([values.numpy() for values in publication.values()])
        for _ in range(3):
            sim.step(visualize=False)
            scene.update(sim.get_physics_dt())
            publication = provider.get_geometry_points()
        actual = np.stack([values.numpy() for values in publication.values()])
        expected = media.data.particle_pos_w.torch.cpu().numpy()
        assert np.any(actual != before)
        np.testing.assert_allclose(actual, expected, atol=1.0e-6)

        state = media.data.particle_state_w.torch.clone()
        state[..., 2] += 0.05
        media.write_particle_state_to_sim_index(state)
        actual = np.stack([values.numpy() for values in provider.get_geometry_points().values()])
        np.testing.assert_allclose(actual, state[..., :3].cpu().numpy(), atol=1.0e-6)


@pytest.fixture
def mpm_object() -> MPMObject:
    """An MPM object over two environments, bound to a Newton model without a simulation."""
    particles = 3
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    for _ in range(2):
        world = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(world)
        # the second particle of the object is kinematic, the last particle belongs to something else
        for i in range(particles + 1):
            world.add_particle(pos=(float(i), 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.0 if i == 1 else 1.0, radius=0.05)
        builder.add_world(world)
    model = builder.finalize(device="cpu")

    manager = object.__new__(NewtonManager)
    manager.backend = SimpleNamespace(model=model, model_changes=set(), device="cpu")
    asset = object.__new__(MPMObject)
    asset._backend_manager, asset._device, asset._check_shapes = manager, "cpu", True
    asset._num_instances, asset._particles_per_object = 2, particles
    asset._particle_offsets = wp.array([0, particles + 1], dtype=wp.int32, device="cpu")
    asset._ALL_INDICES = wp.array([0, 1], dtype=wp.int32, device="cpu")
    asset._ALL_ENV_MASK = wp.ones(2, dtype=wp.bool, device="cpu")
    asset._data = MPMObjectData(asset._particle_offsets, particles, 2, "cpu", backend_manager=manager)
    return asset


def test_material_is_written_for_the_selected_environments_only(mpm_object: MPMObject) -> None:
    """Index and mask writes change the object's particles of the chosen environments and notify the solver."""
    model, backend = mpm_object._backend_manager.backend.model, mpm_object._backend_manager.backend
    friction_before = model.mpm.friction.numpy().copy()

    # one value for all particles of the second environment
    mpm_object.set_material_index(material={"friction": torch.tensor([[0.9]])}, env_ids=[1])
    friction = model.mpm.friction.numpy()
    np.testing.assert_allclose(friction[4:7], 0.9)
    np.testing.assert_array_equal(friction[[0, 1, 2, 3, 7]], friction_before[[0, 1, 2, 3, 7]])
    assert backend.model_changes == {newton.ModelFlags.PARTICLE_PROPERTIES}

    # one value per particle, for the masked environment
    values = wp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=wp.float32, device="cpu")
    mask = wp.array([True, False], dtype=wp.bool, device="cpu")
    mpm_object.set_material_mask(material={"friction": values}, env_mask=mask)
    friction = model.mpm.friction.numpy()
    np.testing.assert_allclose(friction[0:3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(friction[4:7], 0.9)
    np.testing.assert_allclose(mpm_object.data.particle_material("friction").warp.numpy(), [[0.1, 0.2, 0.3], [0.9] * 3])

    # a request with one invalid entry writes nothing, in either setter
    backend.model_changes.clear()
    friction_before = model.mpm.friction.numpy().copy()
    request = {"friction": torch.tensor([[0.7]]), "stiffness": torch.tensor([[1.0]])}
    with pytest.raises(ValueError, match="Unknown MPM material parameter"):
        mpm_object.set_material_index(material=request, env_ids=[0])
    with pytest.raises(ValueError, match="Unknown MPM material parameter"):
        mpm_object.set_material_mask(material={name: values.expand(2, 1) for name, values in request.items()})
    np.testing.assert_array_equal(model.mpm.friction.numpy(), friction_before)
    assert backend.model_changes == set()


def test_density_sets_the_masses_and_keeps_kinematic_particles(mpm_object: MPMObject) -> None:
    """A density becomes mass at the particle's radius; particles without mass stay kinematic."""
    model = mpm_object._backend_manager.backend.model
    volume = 0.001  # Cubic meters for a 0.1 m diameter.

    mpm_object.set_material_index(material={"density": torch.tensor([[2000.0], [3000.0]])})

    np.testing.assert_allclose(model.particle_mass.numpy()[[0, 1, 2]], [2000.0 * volume, 0.0, 2000.0 * volume])
    np.testing.assert_allclose(model.particle_mass.numpy()[[4, 5, 6]], [3000.0 * volume, 0.0, 3000.0 * volume])
    np.testing.assert_allclose(model.particle_inv_mass.numpy()[[0, 1]], [1.0 / (2000.0 * volume), 0.0])
    # the particles that are not the object's keep their mass
    np.testing.assert_array_equal(model.particle_mass.numpy()[[3, 7]], [1.0, 1.0])
    np.testing.assert_allclose(
        mpm_object.data.particle_material("density").warp.numpy(), [[2000.0, 0.0, 2000.0], [3000.0, 0.0, 3000.0]]
    )

    # a density that is not positive and finite leaves the masses as they are
    mass, inv_mass = model.particle_mass.numpy().copy(), model.particle_inv_mass.numpy().copy()
    mpm_object.set_material_index(material={"density": torch.tensor([[0.0], [float("nan")]])})
    mpm_object.set_material_mask(material={"density": torch.tensor([[-1.0], [float("inf")]])})
    mpm_object.set_material_index(material={"density": torch.tensor([[1e-43], [1e-37]])})
    np.testing.assert_array_equal(model.particle_mass.numpy(), mass)
    np.testing.assert_array_equal(model.particle_inv_mass.numpy(), inv_mass)


def test_material_event_samples_per_environment(mpm_object: MPMObject) -> None:
    """A reset shares each draw across particles and leaves unselected environments untouched."""
    env = SimpleNamespace(scene={"sand": mpm_object}, num_envs=2, device="cpu")
    ranges = MPMMaterialRangesCfg(uniform={"density": (1000, 3000)}, log_uniform={"friction": (0.3, 0.9)})
    params = {"asset_cfg": SceneEntityCfg("sand"), "ranges": ranges}
    cfg = EventTermCfg(func=randomize_mpm_material, mode="reset", params=params)
    term = randomize_mpm_material(cfg, env)
    before = mpm_object.data.particle_material("friction").torch.clone()
    term(env, slice(1, 2), **cfg.params)
    friction = mpm_object.data.particle_material("friction").torch
    torch.testing.assert_close(friction[0], before[0])
    assert 0.3 <= friction[1, 0] <= 0.9 and torch.all(friction[1] == friction[1, 0])

    cfg.params["ranges"].log_uniform["friction"] = (0.01, 1.0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        term(env, None, **cfg.params)
    draws = torch.rand((2, 2), generator=torch.Generator().manual_seed(42))
    friction = mpm_object.data.particle_material("friction").torch
    expected = 0.01 ** (1.0 - draws[:, 1:])
    torch.testing.assert_close(friction, expected.expand_as(friction))
    density = mpm_object.data.particle_material("density").torch
    expected = 1000 + 2000 * draws[:, :1]
    torch.testing.assert_close(density[:, ::2], expected.expand(-1, 2))
    assert torch.all(density[:, 1] == 0)


def test_mpm_material_ranges_validate_before_scene_creation():
    cfg = EventTermCfg(func=randomize_mpm_material, mode="reset", params={"asset_cfg": SceneEntityCfg("sand")})
    for ranges, error in (
        (MPMMaterialRangesCfg(), "at least one"),
        (MPMMaterialRangesCfg(uniform={"typo": (0, 1)}), "typo"),
        (MPMMaterialRangesCfg(uniform={"young_modulus": (0, 1e9)}), "young_modulus"),
        (MPMMaterialRangesCfg(log_uniform={"friction": (0, 1)}), "friction"),
        (MPMMaterialRangesCfg(uniform={"density": (1, 2)}, log_uniform={"density": (1, 2)}), "Multiple"),
    ):
        cfg.params["ranges"] = ranges
        with pytest.raises(ValueError, match=error):
            validate(cfg)
