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
def test_default_navigation_agent_uses_only_the_scan():
    """Train and play must resolve the agent without requiring privileged critic observations."""
    task = "IsaacContrib-Navigation-Lidar"
    library = gym.spec(task).kwargs["default_agent"]
    _, agent_cfg = resolve_task_config(task, f"{library}_cfg_entry_point", overrides=[])
    validate(agent_cfg)
    assert agent_cfg.obs_groups == {"actor": ["policy"], "critic": ["policy"]}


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
def test_terminal_rewards_at_time_limit():
    """A timeout cancels a bay bonus, but not a simultaneous collision or aisle departure."""
    cfg = NavigationLidarEnvCfg()
    # First pallet, bay outside the aisle, bay inside the aisle, and an unobstructed start.
    positions = torch.tensor([[2.5, 0.0, 0.0], [22.0, 2.2, 0.0], [22.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    class Scene(dict):
        env_origins = torch.zeros_like(positions)

    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=positions)))
    # The first robot briefly hit a pallet between control ticks.
    forces = torch.zeros(4, cfg.decimation, 1, 1, 3)
    forces[0, 1, 0, 0, 0] = -1.0
    contact = SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w_history=SimpleNamespace(torch=forces)))
    env = SimpleNamespace(
        scene=Scene(robot=robot, contact=contact),
        sim=SimpleNamespace(is_playing=lambda: True),
        num_envs=len(positions),
        device="cpu",
        step_dt=cfg.sim.dt * cfg.decimation,
        episode_length_buf=torch.full((len(positions),), 900),
        max_episode_length=900,
    )
    env.termination_manager = TerminationManager(cfg.terminations, env)
    rewards = RewardManager({"failure": cfg.rewards.failure, "arrival": cfg.rewards.arrival}, env)
    env.termination_manager.compute()
    torch.testing.assert_close(rewards.compute(dt=env.step_dt), torch.tensor([-10.0, -10.0, 0.0, 0.0]))


@pytest.mark.unit
def test_stall_cost_uses_net_progress():
    """Sideways drift earns nothing. At 0.1 m/s half the stall cost cancels forward progress."""
    cfg = NavigationLidarEnvCfg()
    positions = torch.tensor([[0.0, 0.1, 0.0], [1.01, 0.0, 0.0], [2.1, 0.0, 0.0]])
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=positions)))
    drive = SimpleNamespace(start_x=torch.tensor([0.0, 1.0, 2.0]))
    env = SimpleNamespace(
        scene={"robot": robot},
        action_manager=SimpleNamespace(get_term=lambda name: drive),
        termination_manager=SimpleNamespace(terminated=torch.zeros(3, dtype=torch.bool)),
        sim=SimpleNamespace(is_playing=lambda: True),
        num_envs=3,
        device="cpu",
        step_dt=0.1,
    )
    rewards = RewardManager({"progress": cfg.rewards.progress, "stall": cfg.rewards.stall}, env)
    torch.testing.assert_close(rewards.compute(dt=env.step_dt), torch.tensor([-0.02, 0.0, 0.1]))
    cfg.rewards.stall.weight = 0.0
    rewards.set_term_cfg("stall", cfg.rewards.stall)
    torch.testing.assert_close(rewards.compute(dt=env.step_dt), torch.tensor([0.0, 0.01, 0.1]))


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_warehouse_scan_follows_the_moving_base(device):
    """Check wheel motion, tower scans and independent contact resets in two physical worlds."""
    from pxr import Usd, UsdPhysics

    task = "IsaacContrib-Navigation-Lidar"
    cfg = parse_env_cfg(task, device=device, num_envs=2)
    with launch_simulation(cfg), gym.make(task, cfg=cfg) as env, torch.inference_mode():
        obs, _ = env.reset()
        world = env.unwrapped
        scene = world.scene
        robot = scene["robot"]
        # Even a disabled collider inside a referenced asset can change the physics clone route.
        for prim in Usd.PrimRange(scene["warehouse"].prim, Usd.TraverseInstanceProxies()):
            assert not prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.HasAPI(UsdPhysics.CollisionAPI), prim.GetPath()

        scan = obs["policy"]
        cloud = scene["lidar"].data
        assert scan.shape == (2, 360)
        assert scan.dtype == torch.float32 and scan.device == cloud.points.torch.device
        # The tower is 0.2317 m behind the axle. No ray should see Carter itself.
        assert scan.amin() > 2.09
        assert cloud.valid.torch[:, [0, 10, 340, 341]].all()
        assert torch.allclose(cloud.points.torch[:, [0, 340, 341], 0], scan.new_tensor(2.8317), atol=0.002)
        assert torch.allclose(cloud.points.torch[:, 10, 0], scan.new_tensor(6.3317), atol=0.01)
        assert not cloud.valid.torch[:, 180].any()
        assert not cloud.points.torch[:, 180].isfinite().any()
        assert torch.allclose(scan[:, [0, 90, 180]], scan.new_tensor([2.8317, 2.1, 8.0]), atol=0.01)

        # One robot rolls straight, the other pivots left. Neither should terminate on wheel-ground contact.
        drive = scan.new_tensor([[1.0, 0.0], [0.0, 1.2]])
        wheel_ids, _ = robot.find_joints(["joint_wheel_left", "joint_wheel_right"], preserve_order=True)
        start = robot.data.root_link_pos_w.torch[:, 0].clone()
        env.step(drive)
        dx = robot.data.root_link_pos_w.torch[:, 0] - start
        assert 0.0 < dx[0] < world.step_dt  # Acceleration, not a pose update by the requested speed.
        torch.testing.assert_close(mdp.progress(world) * world.step_dt, dx)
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
        torch.testing.assert_close(obs["policy"][0, 0] + position[0, 0], scan.new_tensor(2.8317), atol=0.01, rtol=0)
        # A retained observation must not change when the renderer reuses its point cloud.
        torch.testing.assert_close(scan[:, 0], scan.new_full((2,), 2.8317), atol=0.002, rtol=0)

        # Only the first robot hits the pallet. Its targets and scan must reset immediately.
        for _ in range(70):
            obs, reward, terminated, truncated, _ = env.step(drive)
            if terminated.any():
                break
        assert terminated.tolist() == [True, False] and not truncated.any()
        assert world.termination_manager.get_term("collision").tolist() == [True, False]
        assert reward[0] < -9.0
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
        # Clip a pallet with the chassis's rear corner (clear of all tires) and a barrier with the front tires.
        place_robots([(3.96, 0.32), (5.99, 1.0)])
        env.step(stopped)
        assert world.termination_manager.get_term("collision").all()

        # The tower offset rotates with the chassis; the left ray now looks out the open entrance.
        # The other robot touches a rack without crossing the aisle boundary.
        place_robots([(0.0, 0.0), (1.0, 1.99)], yaw=math.pi / 2)
        obs, _, _, _, _ = env.step(stopped)
        assert torch.allclose(obs["policy"][0, ::90], scan.new_tensor([2.3317, 8.0, 1.8683, 2.6]), atol=0.01)
        assert world.termination_manager.get_term("collision").tolist() == [False, True]

        # Broadside and oblique rays see a continuous face on the pallets (Y) and above
        # the forklift slots of both concrete barriers (X).
        for positions, azimuth, axis, face in (
            (((3.0, 1.0), (9.8, 1.0)), 270, 1, (-0.9, -0.9)),
            (((13.2, -1.0), (20.0, -1.0)), 90, 1, (0.9, 0.5)),
            (((8.9, 1.0), (19.1, -1.0)), 180, 0, (-2.2, -2.2)),
        ):
            place_robots([(x + 0.2317, y) for x, y in positions])
            env.step(stopped)
            hits = cloud.points.torch[:, azimuth - 14 : azimuth + 15, axis]
            assert torch.allclose(hits, scan.new_tensor(face)[:, None], atol=0.005)

        # At z=0.88 m the forward beams hit a carton and the tapered barrier face. The
        # side beams see the shelf cartons, a rack upright and the first pallet's load.
        place_robots([(2.2317, 0.0), (3.2117, 1.0)], lift=0.31)
        obs, _, _, _, _ = env.step(stopped)
        expected = scan.new_tensor([[0.61, 2.25, 2.25], [3.28, 1.11, 0.91]])
        torch.testing.assert_close(obs["policy"][:, [0, 90, 270]], expected, atol=0.02, rtol=0)

        # Recover from a close start without turning back out of the aisle.
        place_robots([(2.0, 0.0), (21.91, 2.0)])
        obs, _, _, _, _ = env.step(stopped)
        # From the second base the 170° ray hits the rack's kick plate at x=21.
        torch.testing.assert_close(cloud.points.torch[1, 170, 0], scan.new_tensor(-0.6783), atol=0.005, rtol=0)
        controller = GapFollower(device)
        for _ in range(135):
            actions = controller(obs["policy"])
            actions[1] = 0
            obs, _, terminated, _, _ = env.step(actions)
            if terminated.any():
                break
        assert not terminated.any()
        assert robot.data.root_link_pos_w.torch[0, 0] - scene.env_origins[0, 0] > 3.4

        # Both reach the line, but only one stays in the aisle.
        at_bay = [(22.1, 0.0), (22.1, 2.2)]
        place_robots(at_bay)
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.all() and not truncated.any()
        assert world.termination_manager.get_term("reached_bay").all()
        torch.testing.assert_close(reward, scan.new_tensor([10.0, -10.0]), atol=0.001, rtol=0)

        # At the time limit the stopped robot pays only the stall cost and the arrival earns no bonus.
        place_robots([(0.0, 0.0), (22.1, 0.0)])
        world.episode_length_buf.fill_(world.max_episode_length - 1)
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.tolist() == [False, True] and truncated.all()
        torch.testing.assert_close(reward, scan.new_tensor([-0.2 * world.step_dt, 0.0]), atol=0.001, rtol=0)

        # With the bonus disabled the same two endings keep only the original failure penalty.
        baseline = parse_env_cfg(task, overrides=["env.rewards.arrival.weight=0.0"])
        world.reward_manager.set_term_cfg("arrival", baseline.rewards.arrival)
        place_robots(at_bay)
        _, reward, _, _, _ = env.step(stopped)
        assert mdp.clean_arrival(world).tolist() == [True, False]
        torch.testing.assert_close(reward, scan.new_tensor([0.0, -10.0]), atol=0.001, rtol=0)
