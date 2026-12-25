# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""An MPM object with streaming settings turns its particles into a pool that follows its anchor bodies."""

from types import SimpleNamespace

import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.assets import MPMObject, MPMObjectCfg, ParticleCacheCfg, StreamingCfg
from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    MPMSolverCfg,
    NewtonBackend,
    NewtonBackendCfg,
    NewtonCfg,
    NewtonManager,
    reset_mpm_solver_state,
)
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, StreamingMPMGridCfg, sample_particle_tile
from newton.solvers import SolverImplicitMPM

from isaaclab.sim import SimulationContext
from isaaclab.test.utils import DeviceScope, test_devices


def _make_streaming_scene(device, num_envs: int, cache_property: list[str] | None = None, coupled: bool = False):
    """Build environments that each hold an anchor body on a test bed, with a cached sand pool on the bed.

    The anchor is a kinematic body of a standalone MPM solver, or with ``coupled`` a free box of the rigid
    entry of a coupled solver whose MPM entry holds the pool.
    """
    activity = pytest.importorskip("newton.solvers.experimental.mpm_activity")
    if not hasattr(activity, "ParticleStreamingCached"):
        pytest.skip("Requires Newton's optional particle streaming with a tile cache.")
    depth, tile, bed_top = 0.2, 0.2, 0.1
    streaming = StreamingCfg(
        tracked_body_names="anchor",
        surface_prim_path="{ENV_REGEX_NS}/TestBed/.*",
        patch_size=(0.4, 0.4),
        tile_size=tile,
        patch_margin=0.2,
        particle_cache=ParticleCacheCfg(
            simulation_capacity_multiplier=1.5,
            max_cached_particles_per_env=4096,
            max_visited_tiles_per_env=24,
            settle_time_s=0.05,
            settle_speed=1.0,
            cache_property=cache_property,
        ),
    )
    half = 0.5 * streaming.pool_size[0]
    spawn = StreamingMPMGridCfg(
        # the sand layer rests on the surface
        lower=(-half, -half, 0.0),
        upper=(half, half, depth),
        voxel_size=0.05,
        particle_placement="cell_center",
        material=MPMParticleMaterialCfg(),
        tile_size=tile,
        simulation_capacity_multiplier=streaming.particle_cache.simulation_capacity_multiplier,
    )
    template, mass, radius = sample_particle_tile(spawn)
    origins = [(10.0 * env, 0.0, 0.0) for env in range(num_envs)]

    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    for env, origin in enumerate(origins):
        world = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(world)
        if coupled:
            anchor = world.add_body(
                xform=wp.transform((origin[0], 0.0, bed_top + depth + 0.06), wp.quat_identity()),
                label=f"/World/envs/env_{env}/anchor",
            )
            world.add_shape_box(anchor, hx=0.05, hy=0.05, hz=0.05)
        else:
            world.add_body(
                xform=wp.transform(origin, wp.quat_identity()),
                is_kinematic=True,
                label=f"/World/envs/env_{env}/anchor",
            )
        world.add_shape_box(
            -1,
            xform=wp.transform((origin[0], 0.0, 0.5 * bed_top), wp.quat_identity()),
            hx=2.0,
            hy=2.0,
            hz=0.5 * bed_top,
            label=f"/World/envs/env_{env}/TestBed/collision",
        )
        for i in range(spawn.get_particle_count()):
            position = tuple(template[i % len(template)] + (origin[0], 0.0, bed_top))
            world.add_particle(pos=position, vel=(0.0, 0.0, 0.0), mass=mass, radius=radius)
        builder.add_world(world)
    if coupled:
        anchors = [r"/World/envs/env_.*/anchor"]
        mpm_cfg = MPMSolverCfg(
            grid_type="sparse",
            grid_padding=0,
            voxel_size=0.05,
            max_iterations=5,
            transfer_scheme="pic",
            separate_worlds=True,
            max_active_cell_count=8192,
        )
        cfg = CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(
                    name="rigid",
                    solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False),
                    bodies=anchors,
                    include_static_shapes=False,
                ),
                CouplerEntryCfg(
                    name="mpm",
                    solver_cfg=mpm_cfg,
                    bodies=[],
                    all_particles=True,
                    include_static_shapes=True,
                    include_child_joints=False,
                    in_place=True,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="rigid", destination="mpm", bodies=anchors, mode="lagged", collision_pipeline=None
                )
            ],
            iterations=1,
        )
        physics_cfg = NewtonCfg(solver_cfg=cfg, use_cuda_graph=True)
        manager = NewtonManager(physics_cfg)
        manager._device = str(device)
        manager._sim = SimpleNamespace(
            get_or_create_backend=lambda _: builder,
            get_clone_plan=lambda: SimpleNamespace(env_template="/World/envs/env_{}"),
            get_physics_step_count=lambda: 0,
            _prepare_newton_visualizer_for_capture=lambda: None,
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SimulationContext, "instance", lambda: manager._sim)
            manager.backend = NewtonBackend(NewtonBackendCfg(physics_cfg=physics_cfg, device=str(device)), dt=0.005)
        manager.initialize_solver()
    else:
        cfg = MPMSolverCfg(
            grid_type="sparse", voxel_size=0.05, max_iterations=5, transfer_scheme="pic", separate_worlds=num_envs > 1
        )
        physics_cfg = NewtonCfg(solver_cfg=cfg, use_cuda_graph=False)
        manager = NewtonManager(physics_cfg)
        manager.backend = NewtonBackend(
            NewtonBackendCfg(physics_cfg=physics_cfg, device=str(device)), builder, dt=0.005
        )
        manager.backend.init_solver()
    # the sand asset of these environments, bound to the model without a simulation
    count = spawn.get_particle_count()
    asset = object.__new__(MPMObject)
    asset.cfg = MPMObjectCfg(
        prim_path="/World/envs/env_.*/Sand",
        spawn=spawn,
        init_state=MPMObjectCfg.InitialStateCfg(pos=(0.0, 0.0, bed_top)),
        streaming=streaming,
    )
    asset._backend_manager, asset._device, asset._check_shapes = manager, str(device), True
    asset._sim = SimpleNamespace(
        get_clone_plan=lambda: SimpleNamespace(positions=np.array(origins), env_template="/World/envs/env_{}")
    )
    asset._num_instances, asset._particles_per_object = num_envs, count
    asset._env_ids = torch.arange(num_envs, device=device)
    asset._instance_of_env = torch.arange(num_envs, device=device)
    asset._particle_offsets = wp.array(np.arange(num_envs) * count, dtype=wp.int32, device=device)
    asset._ALL_INDICES = wp.array(np.arange(num_envs), dtype=wp.int32, device=device)
    asset._ALL_ENV_MASK = wp.ones(num_envs, dtype=wp.bool, device=device)
    asset._data = MPMObjectData(asset._particle_offsets, count, num_envs, str(device), backend_manager=manager)
    asset._create_buffers()
    asset._create_streaming_pool()
    return SimpleNamespace(
        manager=manager,
        asset=asset,
        pool=asset.streaming_pool,
        origins=origins,
        tile=tile,
        depth=depth,
        bed_top=bed_top,
        tile_particles=len(template),
        pool_particles=int(round((streaming.pool_size[0] / tile) ** 2)) * len(template),
    )


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_cached_pool_of_an_mpm_object_follows_its_anchor(device):
    """A cached pool rests on the test bed named by its settings, follows its anchor and stores what was asked."""
    scene = _make_streaming_scene(device, 1, cache_property=["particle_qd", "particle_stress"])
    pool, tile, bed_top = scene.pool, scene.tile, scene.bed_top
    state, model = scene.manager.backend.state_0, scene.manager.backend.model

    # only the requested properties take memory in the store
    assert pool.particle_cache.saved.stress.shape[0] > 0 and pool.particle_cache.saved.qd.shape[0] > 0
    assert pool.particle_cache.saved.elastic.shape[0] == 0 and pool.particle_cache.saved.plastic.shape[0] == 0
    loaded = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
    assert loaded.sum() == scene.pool_particles
    assert (model.particle_mass.numpy() > 0.0).sum() == 4 * scene.tile_particles
    heights = state.particle_q.numpy()[loaded][:, 2]
    assert heights.min() > bed_top and heights.max() < bed_top + scene.depth

    state.body_q.assign(np.array([[2.0 * tile, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    pool.pre_step(state)
    pool.check_status()
    loaded = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
    assert loaded.sum() == scene.pool_particles
    np.testing.assert_allclose(state.particle_q.numpy()[loaded][:, 0].mean(), 2.0 * tile, atol=0.02)

    # An overflow raised in a later update is reported through Lab's post-step check.
    state.body_q.assign(np.array([[4.0 * tile, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    pool.pre_step(state)
    with pytest.raises(RuntimeError, match="visited tile capacity"):
        scene.manager.check_step()

    scene.asset.cfg.streaming.surface_prim_path = "/World/Nothing"
    with pytest.raises(ValueError, match="matches no collision shape"):
        scene.asset._create_streaming_pool()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_resetting_an_mpm_object_forgets_the_kept_sand_of_the_selected_environment(device):
    """Resetting one environment clears its kept sand and regenerates its pool; the other keeps its history."""
    scene = _make_streaming_scene(device, 2)
    pool, tile, backend = scene.pool, scene.tile, scene.manager.backend
    state, model = backend.state_0, backend.model
    worlds = model.particle_world.numpy()

    def move(offset):
        poses = [[origin[0] + offset, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for origin in scene.origins]
        state.body_q.assign(np.array(poses, dtype=np.float32))
        pool.pre_step(state)
        pool.check_status()

    def marked():
        return np.isclose(state.mpm.particle_Jp.numpy(), 0.7)

    initial_mass = model.particle_mass.numpy().max()
    density = wp.full((1, 1), scene.asset.cfg.spawn.material.density * 2, dtype=float, device=device)
    scene.asset.set_material_index(material={"density": density}, env_ids=[1])

    # mark the sand of both windows, then move both pools so that half of each window leaves its pool
    state.mpm.particle_Jp.assign(np.where(model.particle_mass.numpy() > 0.0, 0.7, 1.0).astype(np.float32))
    move(2.0 * tile)
    kept = 8 * scene.tile_particles
    assert pool.particle_cache.cached_particle_counts == (kept, kept)

    # the mask has one entry per environment and a last one for global entities
    mask = wp.array([False, True, False], dtype=wp.bool, device=device)
    reset_mpm_solver_state(backend, world_mask=mask, flags=newton.StateFlags.PARTICLE)
    # resetting the sand asset also resets its pool
    scene.asset.reset(env_ids=[1])
    move(2.0 * tile)
    assert pool.particle_cache.cached_particle_counts == (kept, 0)
    loaded = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
    for env, origin in enumerate(scene.origins):
        sand = state.particle_q.numpy()[loaded & (worlds == env)]
        assert len(sand) == scene.pool_particles
        np.testing.assert_allclose(sand[:, 0].mean(), origin[0] + 2.0 * tile, atol=0.02)
        # Recycling a tile inherits only the density authored for this environment.
        masses = model.particle_mass.numpy()[worlds == env]
        np.testing.assert_allclose(masses[masses > 0.0], initial_mass * (env + 1), rtol=1e-5)
    # the reset environment has fresh sand; the other still holds the sand that stayed in its pool
    assert not marked()[loaded & (worlds == 1)].any()
    assert marked()[loaded & (worlds == 0)].sum() == 2 * scene.tile_particles

    # coming back restores the first environment's kept sand and finds none for the second
    move(0.0)
    assert marked()[loaded_now(model) & (worlds == 0)].sum() == 4 * scene.tile_particles
    assert not marked()[loaded_now(model) & (worlds == 1)].any()


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_pool_of_an_mpm_object_in_a_coupled_solver_follows_a_rigid_body_and_resets(device):
    """A pool of a coupled solver's MPM entry follows a body of the rigid entry through captured steps."""
    scene = _make_streaming_scene(device, 2, coupled=True)
    pool, tile, backend = scene.pool, scene.tile, scene.manager.backend
    state, model = backend.state_0, backend.model
    worlds = model.particle_world.numpy()

    def step(count):
        for _ in range(count):
            backend.step()
        scene.manager.check_step()
        mpm_view = backend.solver.view("mpm")
        np.testing.assert_array_equal(mpm_view.particle_flags.numpy(), model.particle_flags.numpy())
        np.testing.assert_array_equal(mpm_view.particle_mass.numpy(), model.particle_mass.numpy())

    step(4)
    # the steps, with the pool's update inside, run as a captured graph
    assert backend.graphs
    # carry the free boxes of both environments two tiles along X
    joint_q, body_q = state.joint_q.numpy().reshape(2, 7), state.body_q.numpy()
    joint_q[:, 0] += 2.0 * tile
    body_q[:, 0] += 2.0 * tile
    state.joint_q.assign(joint_q.ravel())
    state.body_q.assign(body_q)
    step(4)
    kept = 8 * scene.tile_particles
    assert pool.particle_cache.cached_particle_counts == (kept, kept)
    for env, origin in enumerate(scene.origins):
        sand = state.particle_q.numpy()[loaded_now(model) & (worlds == env)]
        assert len(sand) == scene.pool_particles and np.isfinite(sand).all()
        np.testing.assert_allclose(sand[:, 0].mean(), origin[0] + 2.0 * tile, atol=0.02)

    # resetting the second environment forgets its kept sand and leaves the first one's
    mask = wp.array([False, True, False], dtype=wp.bool, device=device)
    reset_mpm_solver_state(backend, world_mask=mask, flags=newton.StateFlags.PARTICLE)
    scene.asset.reset(env_ids=[1])
    step(2)
    assert pool.particle_cache.cached_particle_counts == (kept, 0)
    assert (loaded_now(model) & (worlds == 1)).sum() == scene.pool_particles


def loaded_now(model):
    """Return which particle slots currently hold sand."""
    return (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
