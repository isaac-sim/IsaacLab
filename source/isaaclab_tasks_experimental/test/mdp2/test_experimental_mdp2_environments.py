# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Smoke tests that build and step every experimental MDP2 task on Newton MJWarp and, where offered, OvPhysX."""

import copy

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import Stage, Step
from isaaclab_experimental.mdp2 import mdp
from isaaclab_tasks_experimental.mdp2.pour.config.franka.franka_env_cfg import STAGES, TRAINING_STARTS
from newton import ShapeFlags
from newton.solvers import SolverImplicitMPM

from isaaclab.sim import SimulationContext
from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks.utils.hydra import PresetTarget, enumerate_task_presets

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")

MDP2_TASKS = sorted(
    spec.id
    for spec in gym.registry.values()
    if str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("isaaclab_tasks_experimental.mdp2.")
)

NUM_GRAPHS = {
    # Older Newton versions need a host check between physics and reset to retain sparse grid failures.
    "IsaacContrib-Franka-Pour-MDP2": 1 if hasattr(SolverImplicitMPM.Config, "preserve_sparse_status_on_reset") else 2,
    "IsaacContrib-Velocity-Flat-UnitreeA1-MDP2": 1,
    "Isaac-Velocity-Flat-AnymalD-MDP2": 1,
    "Isaac-Velocity-Flat-MicroDuck-MDP2": 1,
    "IsaacContrib-Velocity-Flat-UnitreeGo1-MDP2": 1,
}
"""Graphs replayed per captured step. Newton runs PD and ONNX actuators inside the physics graph."""


@pytest.mark.parametrize(
    ("task_name", "physics"),
    [pytest.param(task, "newton_mjwarp", id=task) for task in MDP2_TASKS]
    + [
        pytest.param(task, "ovphysx", id=f"{task}-ovphysx", marks=pytest.mark.ov)
        for task in MDP2_TASKS
        if "ovphysx" in enumerate_task_presets(task)[PresetTarget.PHYSICS]
    ],
)
def test_mdp2_environment_resets_and_steps(task_name, physics):
    env_cfg, _ = resolve_task_config(task_name, None, overrides=[f"physics={physics}"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    # Exercise every training reset generator with a small sample.
    for event in env_cfg.task.to_task_cfg().events.values():
        source = event.params.get("source") if event is not None else None
        if isinstance(source, mdp.FromSources):
            event.params["source"] = replace(
                source,
                sources=[
                    replace(item, num_states=1) if isinstance(item, mdp.FromTask) else item for item in source.sources
                ],
            )
    env = gym.make(task_name, cfg=env_cfg)
    try:
        obs, _ = env.reset(seed=0)
        sim = env.unwrapped.sim
        counts, times = [sim.get_physics_step_count()], [sim.backend_manager.get_simulation_time()]
        for _ in range(3):
            actions = 2.0 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1.0
            obs, reward, terminated, truncated, _ = env.step(actions)
            counts.append(sim.get_physics_step_count())
            times.append(sim.backend_manager.get_simulation_time())
        assert all(torch.isfinite(value).all() for value in [*obs.values(), reward])
        # The eager, capturing, and replayed steps count every physics step, also where one call runs the decimation
        # loop, and advance the time once each.
        steps = [after - before for before, after in zip(counts, counts[1:])]
        assert steps == [env.unwrapped.cfg.decimation] * 3, steps
        for before, after in zip(times, times[1:]):
            assert after - before == pytest.approx(env.unwrapped.step_dt)
        # The second step captured the step's graphs.
        if physics == "newton_mjwarp" and task_name in NUM_GRAPHS:
            assert env.unwrapped.num_graphs == NUM_GRAPHS[task_name]
    finally:
        env.close()


def test_locomotion_world_configs_must_share_gear_ratios():
    """World configs that give a gear-weighted reward different gear ratios fail the build, which then leaves no
    simulation behind."""
    task_name = "Isaac-Humanoid-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=["physics=newton_mjwarp"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    energy = env_cfg.task.rewards.energy
    even_gears = replace(energy, params={**energy.params, "gear_ratio": {".*": 1.0}})
    even = replace(env_cfg.task, rewards=replace(env_cfg.task.rewards, energy=even_gears))
    env_cfg.task = mdp2.split(authored=env_cfg.task, even=even)
    with pytest.raises(ValueError, match="gear ratios"):
        gym.make(task_name, cfg=env_cfg)
    assert SimulationContext.open_simulations() == ()


@pytest.mark.parametrize(
    "physics", ["newton_mjwarp", pytest.param("ovphysx", marks=pytest.mark.ov)], ids=["newton_mjwarp", "ovphysx"]
)
def test_ended_episodes_start_from_the_reset_state(physics):
    """A world whose Ant fell restarts at its reset pose, which the observations of the step that reset it see,
    also where the asset reads its data from the simulation when it is read."""
    task_name = "Isaac-Ant-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=[f"physics={physics}"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env = gym.make(task_name, cfg=env_cfg)
    try:
        env.reset(seed=0)
        robot = env.unwrapped.scene["robot"]
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        env.step(actions)
        pose = robot.data.root_link_pose_w.torch.clone()
        pose[0, 2] = 0.1
        robot.write_root_link_pose_to_sim_index(root_pose=pose[:1], env_ids=[0])
        obs, _, terminated, _, _ = env.step(actions)
        assert terminated.tolist() == [True, False, False, False]
        height = robot.data.default_root_pose.torch[0, 2].item()
        assert robot.data.root_link_pose_w.torch[0, 2].item() == pytest.approx(height)
        assert obs["policy"][0, 0].item() == pytest.approx(height)
    finally:
        env.close()


def test_reset_property_events_replay_in_the_graph_on_newton():
    """On Newton, reset events that randomize materials, masses, inertias, and centers of mass run inside the step's
    CUDA graph and reach the solver in the worlds that reset, every step."""
    task_name = "Isaac-Lift-Franka-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=["physics=newton"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env_cfg.task = env_cfg.task.to_task_cfg()
    names = ("robot_physics_material", "object_physics_inertia", "object_scale_mass")
    events = {name: replace(env_cfg.task.events[name], mode=mdp2.EventMode.RESET) for name in names}
    # The inertias change through their own event only.
    mass = events["object_scale_mass"]
    events["object_scale_mass"] = replace(mass, params={**mass.params, "recompute_inertia": False})
    target = mdp2.Entity("object")
    events["object_com"] = mdp2.Event(
        mdp.randomize_rigid_body_com,
        mode=mdp2.EventMode.RESET,
        inputs={"asset": target, "body_ids": target.bodies(".*")},
        params={"com_range": ((-0.02, 0.02), (-0.02, 0.02), (-0.02, 0.02))},
    )
    env_cfg.task = replace(env_cfg.task, events={**env_cfg.task.events, **events})
    env = gym.make(task_name, cfg=env_cfg)
    try:
        env.reset(seed=0)
        unwrapped = env.unwrapped
        target = unwrapped.scene["object"]
        model = unwrapped.sim.backend_manager.backend.solver.mjw_model
        arrays = (model.geom_friction, model.body_mass, model.body_inertia, model.body_ipos)
        fields = [wp.to_torch(array) for array in arrays]
        for _ in range(3):
            before = [field.clone() for field in fields]
            pose = target.data.root_link_pose_w.torch.clone()
            pose[0, 0] = unwrapped.scene.env_origins[0, 0] + 1.0
            target.write_root_link_pose_to_sim_index(root_pose=pose[:1], env_ids=[0])
            _, _, terminated, _, _ = env.step(torch.zeros(env.action_space.shape, device=unwrapped.device))
            assert terminated.tolist() == [True, False, False, False]
            for field, old in zip(fields, before):
                assert (field != old).flatten(1).any(-1).tolist() == [True, False, False, False]
        assert unwrapped.num_graphs == 1
    finally:
        env.close()


def test_materials_are_drawn_per_shape_from_the_whole_range_without_buckets_on_newton():
    """Without ``num_buckets``, the material event draws each shape's friction from the whole range, as MDP1 does on
    Newton, so that the shapes of a body differ, and leaves the bodies outside ``body_ids`` alone."""
    task_name = "Isaac-Lift-Franka-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=["physics=newton"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    robot = mdp2.Entity("robot")
    event = replace(
        env_cfg.task.events.robot_physics_material,
        inputs={"asset": robot, "body_ids": robot.bodies("panda_link[0-7]")},
        params={"friction_range": (0.5, 1.0), "restitution_range": (0.0, 0.0), "num_buckets": None},
    )
    env_cfg.task.events.robot_physics_material = event
    env = gym.make(task_name, cfg=env_cfg)
    try:
        env.reset(seed=0)
        asset = env.unwrapped.scene["robot"]
        view = asset.root_view
        friction = wp.to_torch(
            view.get_attribute("shape_material_mu", env.unwrapped.sim.backend_manager.backend.model)[:, 0]
        )

        def shapes(pattern: str) -> list[int]:
            body_ids = asset.map_body_ids_to_backend(asset.find_bodies(pattern)[0])
            return [shape for body_id in body_ids for shape in view.body_shapes[body_id]]

        values = friction[:, shapes("panda_link[0-7]")]
        assert ((values >= 0.5) & (values <= 1.0)).all()
        # Continuous draws: no two shapes of a world share a value, also not those of one body.
        assert all(len(row.unique()) == row.numel() for row in values)
        assert len(friction[:, shapes("panda_hand")].unique()) == 1
    finally:
        env.close()


@pytest.mark.ov
def test_lift_randomizes_materials_and_gravity_on_ovphysx():
    """On OvPhysX, Lift draws its materials from the event's buckets, and its gravity curriculum sets the scene's
    gravity and that of every world from the worlds it resets."""
    task_name = "Isaac-Lift-Franka-MDP2"
    env_cfg, _ = resolve_task_config(task_name, None, overrides=["physics=ovphysx"])
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env = gym.make(task_name, cfg=env_cfg)
    try:
        env.reset(seed=0)
        materials = wp.to_torch(env.unwrapped.scene["robot"].root_view.get_material_properties())
        torch.testing.assert_close(materials[..., 0], materials[..., 1])
        buckets = (materials[..., 0] - 0.5) / 0.5 * 250 - 0.5
        torch.testing.assert_close(buckets, buckets.round(), atol=1e-3, rtol=0.0)
        assert len(materials[..., 0].unique()) > 1

        unwrapped = env.unwrapped
        gravity = unwrapped.scene_data.data("scene", "gravity_w").torch
        assert unwrapped.sim.backend_manager.get_gravity() == (0.0, 0.0, 0.0)
        torch.testing.assert_close(gravity, torch.zeros_like(gravity))

        # Halfway through the curriculum, the world whose object left its bounds resets to half the gravity, which
        # becomes the scene's and every world's.
        unwrapped.state.arrays[mdp2.term_state("events.adr", "progress")].torch.fill_(0.5)
        target = unwrapped.scene["object"]
        pose = target.data.root_link_pose_w.torch.clone()
        pose[0, 0] = unwrapped.scene.env_origins[0, 0] + 1.0
        target.write_root_link_pose_to_sim_index(root_pose=pose[:1], env_ids=[0])
        _, _, terminated, _, _ = env.step(torch.zeros(env.action_space.shape, device=unwrapped.device))
        assert terminated.tolist() == [True, False, False, False]
        assert unwrapped.sim.backend_manager.get_gravity() == pytest.approx((0.0, 0.0, -4.905))
        torch.testing.assert_close(gravity, gravity.new_tensor([0.0, 0.0, -4.905]).expand_as(gravity))
    finally:
        env.close()


def _pour_starts(per_stage: int) -> mdp.FromSources:
    """The training starts of Franka Pour with a given number per stage."""
    return replace(TRAINING_STARTS, sources=[replace(item, num_states=per_stage) for item in TRAINING_STARTS.sources])


def test_pour_starts_round_trip_through_a_shared_mdp2_file(tmp_path):
    """Preserve the grasp, joint preload and curriculum command across a save and task change."""
    name = "IsaacContrib-Franka-Pour-MDP2"
    cfg, _ = resolve_task_config(name, None, overrides=[])
    cfg.scene.num_envs = 2
    cfg.sim.device = "cuda:0"
    cfg.task.events.reset.params["source"] = _pour_starts(1)
    # The initial particle grid must follow the final cup pose, even after a configuration override.
    cfg.scene.source_cup.init_state.pos = (0.6, 0.0, 0.1)
    cfg.scene.source_cup.init_state.rot = (0.6, 0.0, 0.0, 0.8)
    with gym.make(name, cfg=cfg) as env:
        u = env.unwrapped
        generated = mdp.get_reset_states(u.state)
        states = generated.states
        assert generated.size == 8
        held = states["reset_info"][:, 1].bool()
        assert held.sum() == generated.size // 2
        assert (states["source_pose"][~held, 2].abs() < 1e-5).all()
        assert (states["source_pose"][held, 2] > 0.0).all()

        # The initial grasp must use the restored hand pose, even on the first reset from a table start.
        generated.pin((~held).nonzero().flatten()[: u.num_envs])
        env.reset(seed=42)
        generated.pin(held.nonzero().flatten()[: u.num_envs])
        obs, _ = env.reset(seed=42)
        assert (obs["media"][:, 6] == 1.0).all()
        baseline = u.state.arrays[mdp2.term_state("quantities.learning", "baseline")].torch
        first = baseline.clone()
        env.reset(seed=42)
        torch.testing.assert_close(baseline, first)

        path = tmp_path / "starts.pt"
        generated.save(path)
        playback, _ = resolve_task_config(name, None, overrides=[])
        playback.task.events.reset.params["source"] = mdp.FromFile(path)
        playback.play_mode()
        u.update_task(playback.task)
        bank = mdp.get_reset_states(u.state)
        for key, value in bank.states.items():
            torch.testing.assert_close(value, states[key], rtol=0, atol=0)

        # A held start with fingers inside the source cup must never enter the bank.
        blocked = copy.deepcopy(STAGES["lift"])
        blocked.events["arm"].params["opening"] = 0.01
        playback.task.events.reset.params["source"] = mdp.FromTask(blocked, num_states=1, max_rolls=32)
        with pytest.raises(RuntimeError, match="fewer than 1 valid reset states"):
            u.update_task(playback.task)


def test_pour_credits_only_safe_delivery_and_refills_ended_worlds():
    """Delivery, spill, partial transfer and invalid robot or cup state in a single control step."""

    def transfer(env):
        # Place particles after physics so contact variation cannot move them across a boundary.
        positions = env.scene["media"].data.particle_pos_w.torch
        target = env.scene["target_cup"].data.root_link_pose_w.torch[:, :3]
        positions[:2] = target[:2, None]
        positions[:2, :, 2] += 0.03
        # Still over 75% delivered in world one, but 20% spilled on the table.
        positions[1, : positions.shape[1] // 5] = env.scene.env_origins[1]
        half = positions.shape[1] // 2
        positions[2, :half] = target[2]
        positions[2, :half, 2] += 0.03
        env.scene["media"].write_particle_pos_to_sim_mask(positions)
        # A bad source pose must end the episode without leaking NaNs into the learner's final observations.
        pose = env.scene_data.data("source_cup", "root_link_pose_w").torch
        pose[3, 0] = float("nan")
        pose[4, 3] = float("nan")
        env.scene_data.data("robot", "joint_pos").torch[5, 7] = float("nan")
        env.scene_data.data("robot", "joint_vel").torch[6, 8] = float("nan")

    name = "IsaacContrib-Franka-Pour-MDP2"
    cfg, _ = resolve_task_config(name, None, overrides=[])
    cfg.scene.num_envs = 7
    cfg.sim.device = "cuda:0"
    cfg.compute_final_obs = True
    cfg.task.events.reset.params["source"] = _pour_starts(4)
    cfg.task.commands.target.params["fraction"] = 0.75
    cfg.step.insert(cfg.step.index(Step.EVALUATE), Stage(transfer))
    with gym.make(name, cfg=cfg) as env:
        u = env.unwrapped
        bank = mdp.get_reset_states(u.state)
        bank.pin(torch.arange(u.num_envs, device=u.device))
        obs, _ = env.reset(seed=0)
        assert (obs["policy"][:, 15] == 0.75).all()
        actions = torch.zeros(env.action_space.shape, device=u.device)
        obs, rewards, terminated, truncated, extras = env.step(actions)
        assert terminated.tolist() == [True, True, False, True, True, True, True]
        assert not truncated.any()
        torch.testing.assert_close(rewards, actions.new_tensor([5.0, -1.0, 0.0, -1.0, -1.0, -1.0, -1.0]))
        assert all(torch.isfinite(value[terminated]).all() for value in extras["final_obs"].values())
        assert [obs[key].shape[1] for key in ("policy", "media", "privileged")] == [62, 22, 1]
        # Ended worlds have fresh source fills. The third still holds half a cup in each bowl.
        torch.testing.assert_close(obs["media"][terminated, 6:9], actions.new_tensor([[1, 0, 0]]).expand(6, -1))
        torch.testing.assert_close(obs["media"][2, 6:9], actions.new_tensor([0.5, 0.5, 0.0]))
        assert bank.episode_counts[:7].tolist() == [1, 1, 0, 1, 1, 1, 1]
        assert bank.success_rate[:2].tolist() == [1.0, 0.0]


def test_filled_pour_cups_stay_on_table_and_spills_land_on_ground():
    """A filled cup stays at rest and particles spilled beyond the table land on the floor."""
    name = "IsaacContrib-Franka-Pour-MDP2"
    cfg, _ = resolve_task_config(name, None, play_mode=True, overrides=[])
    # Playback starts with the cup on the table and the gripper clear of it.
    rows = torch.arange(4)
    cfg.scene.num_envs = len(rows)
    cfg.sim.device = "cuda:0"
    with gym.make(name, cfg=cfg) as env:
        u = env.unwrapped
        mdp.get_reset_states(u.state).pin(rows)
        env.reset(seed=0)
        cup = u.scene["source_cup"]
        initial = cup.data.root_link_pose_w.torch[:, :3].clone()
        actions = torch.zeros(env.action_space.shape, device=u.device)
        for _ in range(15):
            env.step(actions)
        assert (u.episode_length_buf == 15).all(), "A filled cup ended its episode during half a second at rest."
        torch.testing.assert_close(cup.data.root_link_pose_w.torch[:, :3], initial, atol=0.005, rtol=0)

        # Let particles spilled beyond the table settle without an automatic reset.
        cfg.task.terminations.failure = None
        u.update_task(cfg.task)
        model = u.sim.backend_manager.backend.model
        table_shapes = [index for index, label in enumerate(model.shape_label) if "/Table/" in label]
        assert table_shapes, "The stationary table must retain its collision geometry."
        assert (model.shape_body.numpy()[table_shapes] == -1).all()
        assert (model.shape_flags.numpy()[table_shapes] & ShapeFlags.COLLIDE_SHAPES).any()

        media = u.scene["media"]
        points = media.data.particle_pos_w.torch.clone()
        points[..., :2] -= points[..., :2].mean(dim=1, keepdim=True)
        points[..., 2] -= points[..., 2].amin(dim=1, keepdim=True)
        points += u.scene.env_origins[:, None] + points.new_tensor((-0.4, 0.6, 0.035))
        media.write_particle_pos_to_sim_mask(points)
        media.write_particle_velocity_to_sim_mask(torch.zeros_like(points))
        for _ in range(30):
            obs, rewards, _, _, _ = env.step(actions)

        heights = media.data.particle_pos_w.torch[..., 2] - u.scene.env_origins[:, 2, None]
        ground_height = cfg.scene.plane.init_state.pos[2]
        assert torch.all(heights > ground_height - 0.005)
        assert torch.all(heights < ground_height + 0.05)
        assert (rewards == -1.0).all()
        # Only in-bounds particles count as spilled. None should remain airborne.
        assert (obs["media"][:, 8] == 1.0).all()
        assert torch.count_nonzero(obs["media"][:, -1]) == 0
