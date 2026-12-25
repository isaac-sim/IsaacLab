# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scan-driven steering and tiled warehouse navigation."""

import math
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

from isaaclab.app import launch_simulation
from isaaclab.managers import RewardManager, TerminationManager
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import to_dict, validate

from isaaclab_tasks.contrib.lidar_navigation import mdp
from isaaclab_tasks.contrib.lidar_navigation.navigation_env_cfg import NavigationLidarEnvCfg
from isaaclab_tasks.contrib.lidar_navigation.policy import GapFollower
from isaaclab_tasks.utils import parse_env_cfg, resolve_task_config


@pytest.mark.unit
def test_navigation_play_uses_only_the_scan_and_the_full_course():
    """The registered playback configuration must not sample short training episodes."""
    task = "IsaacContrib-Navigation-Lidar"
    library = gym.spec(task).kwargs["default_agent"]
    env_cfg, agent_cfg = resolve_task_config(task, f"{library}_cfg_entry_point", play_mode=True, overrides=[])
    validate(agent_cfg)
    assert agent_cfg.obs_groups == {"actor": ["policy"], "critic": ["policy"]}
    assert env_cfg.curriculum is None and env_cfg.events.practice_exit is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("output_frame_of_reference", "WORLD", "SENSOR"),
        ("tiled_subsampling", 2, "360"),
        pytest.param("azimuth_deg", list(reversed(range(360))), "azimuth", id="reversed-bearings"),
        ("instant_lidar", False, "instant_lidar"),
        ("update_period", 0.1, "update_period"),
    ],
)
def test_incompatible_navigation_scan(field, value, message):
    """Reject valid sensor configurations that would give the policy misaligned or stale ranges."""
    cfg = NavigationLidarEnvCfg()
    setattr(cfg.scene.lidar, field, value)
    with pytest.raises(ValueError, match=message):
        validate(cfg)


@pytest.mark.unit
def test_contact_history_covers_every_physics_step():
    """Changing decimation must not let an impact disappear before termination checks."""
    cfg = NavigationLidarEnvCfg()
    cfg.decimation += 1
    with pytest.raises(ValueError, match="every physics step"):
        validate(cfg)


@pytest.mark.unit
def test_warehouse_actor_speed_mean():
    """Training, playback and export must interpret the two network outputs in the same units."""
    obs = TensorDict({"policy": torch.full((1, 360), 8.0)}, batch_size=[1])

    def make_actor(key):
        _, cfg = resolve_task_config("IsaacContrib-Navigation-Lidar", key, overrides=[])
        model, kwargs = resolve_class(to_dict(cfg.actor))
        return model(obs, cfg.obs_groups, "actor", 2, **kwargs).eval()

    actor = make_actor("rsl_rl_cfg_entry_point")
    legacy = make_actor("rsl_rl_legacy_cfg_entry_point")
    # Loading an old physical-speed checkpoint as speed logits would silently change its actions.
    with pytest.raises(RuntimeError, match="state_dict"):
        actor.load_state_dict(legacy.state_dict())

    # Zero logits mean half forward speed but no turning.
    for param in actor.mlp.parameters():
        torch.nn.init.zeros_(param)
    torch.testing.assert_close(actor(obs), torch.tensor([[0.8, 0.0]]))

    # A negative speed logit of -ln(3) gives quarter speed. Yaw must pass through unchanged.
    network = next(module for module in actor.modules() if isinstance(module, MLP))
    with torch.no_grad():
        network.output_layer.bias.copy_(torch.tensor([-math.log(3), -1.25]))
    expected = torch.tensor([[0.4, -1.25]])
    actor(obs, stochastic_output=True)
    torch.testing.assert_close(actor.output_mean, expected)
    torch.testing.assert_close(actor(obs), expected)
    torch.testing.assert_close(torch.jit.script(actor.as_jit())(obs["policy"]), expected)
    torch.testing.assert_close(actor.as_onnx()(obs["policy"]), expected)


@pytest.mark.unit
def test_gap_follower_brakes_and_turns_away_from_obstructions():
    """A wall just left or right of the forward ray requires opposite turns across the azimuth seam."""
    scan = torch.full((5, 360), 8.0)
    scan[1, 1:66] = 1.0
    scan[2, -65:] = 1.0
    # A close frontal return intersects every candidate corridor. Turn in place toward the open side.
    scan[3, :66] = 0.44
    scan[3, -15:] = 0.44
    scan[4, -65:] = 0.44
    scan[4, :16] = 0.44
    speed, turn = GapFollower("cpu")(scan).unbind(dim=1)
    assert turn[1] < 0 < turn[2]
    assert turn[0] == 0
    assert (speed[1:3] < speed[0]).all()
    assert (speed[3:] == 0).all()
    assert turn[3] < 0 < turn[4]


@pytest.mark.unit
def test_corridor_rewards_braking_turning_and_resuming_motion():
    """Prefer a braking turn at a wall and forward motion once the same path opens."""
    cfg = NavigationLidarEnvCfg()
    step_dt = cfg.sim.dt * cfg.decimation
    drive = SimpleNamespace(cfg=cfg.actions.drive, start_x=torch.zeros(1), start_heading=torch.zeros(1))
    data = SimpleNamespace(
        root_link_pos_w=SimpleNamespace(torch=torch.zeros(1, 3)),
        root_link_lin_vel_b=SimpleNamespace(torch=torch.zeros(1, 3)),
        heading_w=SimpleNamespace(torch=torch.zeros(1)),
    )
    done = torch.zeros(1, dtype=torch.bool)
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        action_manager=SimpleNamespace(get_term=lambda name: drive),
        termination_manager=SimpleNamespace(dones=done, terminated=done, time_outs=done, get_term=lambda name: done),
        obs_buf={},
        sim=SimpleNamespace(is_playing=lambda: True),
        num_envs=1,
        device="cpu",
        step_dt=step_dt,
    )
    rewards = RewardManager(cfg.rewards, env)

    def score(scan, speed=0.0, *, initial_speed=None, heading=0.0, turn=0.0):
        env.obs_buf["policy"] = scan.unsqueeze(0)
        drive.start_heading[0] = math.radians(heading)
        data.heading_w.torch[0] = math.radians((heading + turn + 180) % 360 - 180)
        data.root_link_lin_vel_b.torch[0, 0] = speed
        mean_speed = speed if initial_speed is None else (initial_speed + speed) / 2
        data.root_link_pos_w.torch[0, 0] = mean_speed * step_dt * math.cos(math.radians(heading))
        return rewards.compute(dt=step_dt).item()

    # A single long ray is a slit. Only the wide opening on the left offers a long path ahead.
    wall = torch.full((360,), 1.2)
    wall[0] = 8.0
    wall[10:86] = 6.0
    wall[275:351] = 2.0
    wall[120:241] = 8.0
    mirrored = wall.flip(0).roll(1)
    pivot = score(wall, heading=179, turn=2)
    assert 0 >= pivot > score(wall, heading=179) > score(wall, heading=179, turn=-2)
    assert pivot == pytest.approx(score(mirrored, heading=-179, turn=-2), abs=1e-6)
    assert pivot > score(mirrored, heading=-179, turn=2)
    assert score(wall, 0.4) > score(wall, 1.6)
    assert score(torch.full_like(wall, 0.31), 1.6) < 0

    # The close hit is inside every forward strip. Pivot toward the open side, not into the rack.
    close = torch.full_like(wall, 8.0)
    close[:16] = 0.31
    close[-65:] = 0.31
    assert 0 >= score(close, turn=2) > score(close) > score(close, turn=-2)
    assert score(close.flip(0).roll(1), turn=-2) > score(close.flip(0).roll(1), turn=2)

    # At equal displacement, prefer restarting to stopping beside a corner that grazes the forward strip.
    clear = torch.full_like(wall, 8.0)
    corner = clear.clone()
    corner[50:100] = 0.41
    assert score(corner, 0.12, initial_speed=0.0) > score(corner, 0.0, initial_speed=0.12)
    assert score(clear, 1.6) > score(clear, 0.4) > score(clear)
    assert score(clear) < 0 and score(clear, 0.4) + score(clear, -0.4) < 0
    # Past the racks, an unobstructed diagonal can still lead out of the aisle.
    assert score(clear, 0.8, heading=-30, turn=1) > score(clear, 0.8, heading=-30, turn=-1)


@pytest.mark.unit
def test_stall_cost_tracks_individual_robots_and_resets():
    """Allow a short braking pause, but discourage sustained idling when a way out is visible."""
    cfg = NavigationLidarEnvCfg()
    scan = torch.full((4, 360), 8.0)
    scan[2] = 0.31  # No visible escape.
    scan[3, :16] = 0.31
    scan[3, -65:] = 0.31
    heading = torch.zeros(len(scan))
    speed = torch.zeros(len(scan), 3)
    data = SimpleNamespace(heading_w=SimpleNamespace(torch=heading), root_link_lin_vel_b=SimpleNamespace(torch=speed))
    drive = SimpleNamespace(cfg=cfg.actions.drive, start_heading=torch.zeros_like(heading))
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        action_manager=SimpleNamespace(get_term=lambda name: drive),
        termination_manager=SimpleNamespace(dones=torch.zeros(len(scan), dtype=torch.bool)),
        obs_buf={"policy": scan},
        sim=SimpleNamespace(is_playing=lambda: True),
        num_envs=len(scan),
        device="cpu",
        step_dt=cfg.sim.dt * cfg.decimation,
        max_episode_length_s=cfg.episode_length_s,
    )
    rewards = RewardManager({"corridor": cfg.rewards.corridor}, env)
    initial = rewards.compute(dt=env.step_dt).clone()
    for _ in range(6):
        torch.testing.assert_close(rewards.compute(dt=env.step_dt), initial)
    for _ in range(30):
        stalled = rewards.compute(dt=env.step_dt).clone()
    assert stalled[0] < initial[0] and stalled[3] < initial[3]
    assert stalled[2] == initial[2]
    rewards.reset(torch.tensor([0], dtype=torch.int32))
    partial = rewards.compute(dt=env.step_dt)
    assert partial[0] == initial[0] and partial[1] == stalled[1]
    speed[1, 0] = 0.5
    heading[3] = math.radians(2)
    rewards.compute(dt=env.step_dt)
    speed.zero_()
    heading.zero_()
    torch.testing.assert_close(rewards.compute(dt=env.step_dt), initial)


@pytest.mark.unit
def test_clean_arrival_and_failure_are_single_terminal_events():
    """Contact or aisle departure always overrides success, even with simultaneous terminations."""
    cfg = NavigationLidarEnvCfg()
    step_dt = cfg.sim.dt * cfg.decimation
    max_steps = math.ceil(cfg.episode_length_s / step_dt)
    # The first three advance equally with different endings. The others drift sideways and roll back.
    positions = torch.tensor([[2.5, 0.0, 0.0], [22.0, 2.2, 0.0], [22.0, 0.0, 0.0], [0.0, 0.1, 0.0], [-0.01, 0.0, 0.0]])
    heading = torch.zeros(len(positions))
    drive = SimpleNamespace(
        cfg=cfg.actions.drive, start_x=torch.tensor([2.48, 21.98, 21.98, 0.0, 0.0]), start_heading=heading
    )

    class Scene(dict):
        env_origins = torch.zeros_like(positions)

    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=SimpleNamespace(torch=positions),
            root_link_lin_vel_b=SimpleNamespace(torch=torch.zeros_like(positions)),
            heading_w=SimpleNamespace(torch=heading),
        )
    )
    # The first robot briefly hit a pallet between control ticks.
    forces = torch.zeros(len(positions), cfg.decimation, 1, 1, 3)
    forces[0, 1, 0, 0, 0] = -1.0
    forces[1, 2, 0, 0, 0] = 1.0  # A collision and an aisle departure are still one failure.
    contact = SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=forces)))
    env = SimpleNamespace(
        scene=Scene(robot=robot, contact=contact),
        action_manager=SimpleNamespace(get_term=lambda name: drive),
        obs_buf={"policy": torch.full((len(positions), 360), 8.0)},
        sim=SimpleNamespace(is_playing=lambda: True),
        num_envs=len(positions),
        device="cpu",
        step_dt=step_dt,
        episode_length_buf=torch.tensor([max_steps, 1, 1, max_steps, 1]),
        max_episode_length=max_steps,
    )
    env.termination_manager = TerminationManager(cfg.terminations, env)
    rewards = RewardManager(cfg.rewards, env)
    env.termination_manager.compute()
    assert env.termination_manager.get_term("collision")[0] and env.termination_manager.time_outs[0]
    assert mdp.clean_arrival(env).tolist() == [False, False, True, False, False]
    reward = rewards.compute(dt=step_dt)
    assert reward[0] < 0 < reward[2]
    torch.testing.assert_close(reward[:3], torch.tensor([-1.0, -1.0, 1.0]) * cfg.rewards.outcome.weight)
    assert reward[3] <= 0 and reward[4] < 0


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_warehouse_scan_follows_the_moving_base(device):
    """Check wheel motion, centered scans and independent contact resets in two physical worlds."""
    from pxr import Usd, UsdPhysics

    task = "IsaacContrib-Navigation-Lidar"
    cfg = parse_env_cfg(task, device=device, num_envs=2)
    # Exercise both ends of the practice schedule in one control step.
    cfg.curriculum.exit_practice.params["modify_params"].update(initial_value=1.0, start_step=0, end_step=1)
    with launch_simulation(cfg), gym.make(task, cfg=cfg) as env, torch.inference_mode():
        obs, _ = env.reset()
        world = env.unwrapped
        scene = world.scene
        robot = scene["robot"]
        position = robot.data.root_link_pos_w.torch - scene.env_origins
        assert ((position[:, 0] > 19.0) & (position[:, 0] < 22.0)).all()
        assert ((position[:, 1] > -2.1) & (position[:, 1] < -0.5)).all()
        assert obs["policy"].amin(dim=1).max() < 2.0
        _, _, terminated, truncated, _ = env.step(position.new_zeros((2, 2)))
        assert not (terminated | truncated).any()
        held = robot.data.root_link_pos_w.torch[1].clone()
        world.reset(env_ids=torch.tensor([0], dtype=torch.int32, device=device))
        torch.testing.assert_close(robot.data.root_link_pos_w.torch[1], held)
        torch.testing.assert_close(robot.data.root_link_pos_w.torch[0, :2], scene.env_origins[0, :2])
        obs, _ = env.reset()
        # Even a disabled collider inside a referenced asset can change the physics clone route.
        for prim in Usd.PrimRange(scene["warehouse"].prim, Usd.TraverseInstanceProxies()):
            assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.CollisionAPI), prim.GetPath()

        scan = obs["policy"]
        cloud = scene["lidar"].data
        assert scan.shape == (2, 360)
        assert scan.dtype == torch.float32 and scan.device == cloud.points.torch.device
        # The first pallet is 2.6 m ahead. The 10° beam clears it and hits the concrete barrier.
        assert scan.amin() > 2.09
        assert cloud.valid.torch[:, [0, 10, 340, 341]].all()
        assert torch.allclose(cloud.points.torch[:, [0, 340, 341], 0], scan.new_tensor(2.6), atol=0.002)
        assert torch.allclose(cloud.points.torch[:, 10, 0], scan.new_tensor(6.1), atol=0.01)
        assert not cloud.valid.torch[:, 180].any()
        assert not cloud.points.torch[:, 180].isfinite().any()
        assert torch.allclose(scan[:, [0, 90, 180]], scan.new_tensor([2.6, 2.1, 8.0]), atol=0.01)

        # One robot rolls straight, the other pivots left. Neither should terminate on wheel-ground contact.
        drive = scan.new_tensor([[1.0, 0.0], [0.0, 1.2]])
        wheel_ids, _ = robot.find_joints(["joint_wheel_left", "joint_wheel_right"], preserve_order=True)
        start = robot.data.root_link_pos_w.torch[:, 0].clone()
        _, reward, _, _, _ = env.step(drive)
        dx = robot.data.root_link_pos_w.torch[:, 0] - start
        assert 0.0 < dx[0] < world.step_dt  # Acceleration, not a pose update by the requested speed.
        torch.testing.assert_close(mdp.progress(world) * world.step_dt, dx)
        assert reward[0] < dx[0]  # At reset the forward corridor still leads into the pallet.
        targets = robot.actuators.target_command.velocity.torch
        expected = scan.new_tensor([[1.0, 1.0], [-0.24792, 0.24792]]) / 0.14
        torch.testing.assert_close(targets[:, wheel_ids], expected)
        for _ in range(29):
            obs, _, terminated, truncated, _ = env.step(drive)
            assert not (terminated | truncated).any()
        position = robot.data.root_link_pos_w.torch - scene.env_origins
        assert position[0, 0] > 0.6 and position[0, 1].abs() < 0.05
        assert robot.data.root_link_quat_w.torch[1, 2] > 0.3
        assert scene["contact"].data.net_normal_forces_w.torch[:, :, 2].sum(dim=1).amin() > 100.0
        torch.testing.assert_close(obs["policy"][0, 0] + position[0, 0], scan.new_tensor(2.6), atol=0.01, rtol=0)
        # A retained observation must not change when the renderer reuses its point cloud.
        torch.testing.assert_close(scan[:, 0], scan.new_full((2,), 2.6), atol=0.002, rtol=0)

        # Only the first robot hits the pallet. Its targets and scan must reset immediately.
        for _ in range(70):
            obs, _, terminated, truncated, _ = env.step(drive)
            if terminated.any():
                break
        assert terminated.tolist() == [True, False] and not truncated.any()
        assert world.termination_manager.get_term("collision").tolist() == [True, False]
        torch.testing.assert_close(obs["policy"][0], scan[0], atol=0.002, rtol=0)
        assert not targets[0].any()
        torch.testing.assert_close(targets[1, wheel_ids], expected[1])
        assert robot.data.joint_vel.torch[0].abs().max() < 1e-4
        assert mdp.progress(world)[0].abs() < 1e-4

        def place_robots(xy, *, lift=0.0, yaw=0.0):
            env.reset()
            pose = robot.data.default_root_pose.torch.clone()
            pose[:, :3] += scene.env_origins
            pose[:, :2] += scan.new_tensor(xy)
            pose[:, 2] += lift
            pose[:, 5:] = scan.new_tensor([math.sin(yaw / 2), math.cos(yaw / 2)])
            robot.write_root_pose_to_sim_index(root_pose=pose)
            world.sim.forward()

        stopped = torch.zeros_like(drive)
        # The forward ray can miss this close to the pallet. Oblique hits must still trigger braking.
        controller = GapFollower(device)
        place_robots([(2.31, 0.0), (2.4, 0.0)])
        obs, _, terminated, truncated, _ = env.step(stopped)
        assert not (terminated | truncated).any()
        assert (controller(obs["policy"])[:, 0] == 0.0).all()

        # Clip a pallet with the chassis's rear corner (clear of all tires) and a barrier with the front tires.
        place_robots([(3.96, 0.32), (5.99, 1.0)])
        env.step(stopped)
        assert world.termination_manager.get_term("collision").all()

        # With a quarter turn the left ray now looks out the open entrance.
        # The other robot touches a rack without crossing the aisle boundary.
        place_robots([(0.0, 0.0), (1.0, 1.99)], yaw=math.pi / 2)
        obs, _, _, _, _ = env.step(stopped)
        assert torch.allclose(obs["policy"][0, ::90], scan.new_tensor([2.1, 8.0, 2.1, 2.6]), atol=0.01)
        assert world.termination_manager.get_term("collision").tolist() == [False, True]

        # Broadside and oblique rays see a continuous face on the pallets (Y) and above
        # the forklift slots of both concrete barriers (X).
        for positions, azimuth, axis, face in (
            (((3.0, 1.0), (9.8, 1.0)), 270, 1, (-0.9, -0.9)),
            (((13.2, -1.0), (20.0, -1.0)), 90, 1, (0.9, 0.5)),
            (((8.9, 1.0), (19.1, -1.0)), 180, 0, (-2.2, -2.2)),
        ):
            place_robots(positions)
            env.step(stopped)
            hits = cloud.points.torch[:, azimuth - 14 : azimuth + 15, axis]
            assert torch.allclose(hits, scan.new_tensor(face)[:, None], atol=0.005)

        # At z=0.88 m the forward beams hit a carton and the tapered barrier face. The
        # side beams see the shelf cartons, a rack upright and the first pallet's load.
        place_robots([(2.0, 0.0), (2.98, 1.0)], lift=0.31)
        obs, _, _, _, _ = env.step(stopped)
        expected = scan.new_tensor([[0.61, 2.25, 2.25], [3.28, 1.11, 0.91]])
        torch.testing.assert_close(obs["policy"][:, [0, 90, 270]], expected, atol=0.02, rtol=0)

        # Recover from a close start without turning back out of the aisle.
        place_robots([(2.0, 0.0), (21.91, 2.0)])
        obs, _, _, _, _ = env.step(stopped)
        # From the second base the 170° ray hits the rack's kick plate at x=21.
        torch.testing.assert_close(cloud.points.torch[1, 170, 0], scan.new_tensor(-0.91), atol=0.005, rtol=0)
        for _ in range(135):
            actions = controller(obs["policy"])
            actions[1] = 0
            obs, _, terminated, _, _ = env.step(actions)
            if terminated.any():
                break
        assert not terminated.any()
        assert robot.data.root_link_pos_w.torch[0, 0] - scene.env_origins[0, 0] > 3.4

        # Both reach the line, but only one stays in the aisle.
        place_robots([(22.1, 0.0), (22.1, 2.2)])
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.all() and not truncated.any()
        assert world.termination_manager.get_term("reached_bay").all()
        assert mdp.clean_arrival(world).tolist() == [True, False]
        assert reward[0] > 0 > reward[1]

        # At 30 Hz the 30-second deadline falls on step 900, even if Carter reaches the bay then.
        limit = world.max_episode_length
        assert limit == 900
        place_robots([(0.0, 0.0), (22.1, 0.0)])
        world.episode_length_buf[:] = world.episode_length_buf.new_tensor([limit - 2, limit - 1])
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.tolist() == [False, True] and truncated.tolist() == [False, True]
        assert not mdp.clean_arrival(world).any()
        assert (reward <= 0).all()
