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
from isaaclab.managers import ActionManager, RewardManager, TerminationManager
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import to_dict, validate

from isaaclab_tasks.contrib.lidar_navigation import mdp
from isaaclab_tasks.contrib.lidar_navigation.navigation_env_cfg import NavigationLidarEnvCfg
from isaaclab_tasks.contrib.lidar_navigation.policy import GapFollower
from isaaclab_tasks.contrib.lidar_navigation.warehouse import EXIT_X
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
    positions = torch.tensor([[2.2, 0.0, 0.0], [EXIT_X, 2.2, 0.0], [EXIT_X, 0.0, 0.0], [0.0, 0.0, 0.0]])

    class Scene(dict):
        env_origins = torch.zeros_like(positions)

    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=positions)))
    env = SimpleNamespace(
        scene=Scene(robot=robot),
        sim=SimpleNamespace(is_playing=lambda: True),
        num_envs=len(positions),
        device="cpu",
        step_dt=cfg.sim.dt,
        episode_length_buf=torch.full((len(positions),), 900),
        max_episode_length=900,
    )
    env.termination_manager = TerminationManager(cfg.terminations, env)
    rewards = RewardManager({"failure": cfg.rewards.failure, "arrival": cfg.rewards.arrival}, env)
    env.termination_manager.compute()
    torch.testing.assert_close(rewards.compute(dt=env.step_dt), torch.tensor([-10.0, -10.0, 0.0, 0.0]))


@pytest.mark.unit
def test_progress_spans_the_control_step():
    """Reward the displacement of each control step, including a turn symmetric about the aisle normal."""
    cfg = NavigationLidarEnvCfg(decimation=4)
    step_dt = cfg.decimation * cfg.sim.dt
    yaw = math.pi / 2 + 2.4 * step_dt / 2
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]])
    robot = SimpleNamespace(
        data=SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose)),
        write_root_pose_to_sim_index=lambda root_pose: pose.copy_(root_pose),
    )
    env = SimpleNamespace(
        cfg=cfg,
        sim=SimpleNamespace(is_playing=lambda: True),
        scene={"robot": robot},
        num_envs=1,
        device="cpu",
        physics_dt=cfg.sim.dt,
    )
    env.action_manager = ActionManager(cfg.actions, env)
    for turn in (0.0, -2.4):
        start_x = pose[:, 0].clone()
        env.action_manager.process_action(torch.tensor([[1.6, turn]]))
        for _ in range(cfg.decimation):
            env.action_manager.apply_action()
        torch.testing.assert_close(mdp.progress(env) * step_dt, pose[:, 0] - start_x)
    torch.testing.assert_close(mdp.progress(env), torch.zeros(1))


@pytest.mark.integration
@pytest.mark.rendering
@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_warehouse_scan_follows_the_moving_base(device):
    """Check per-robot scans, rewards and resets after a collision or arrival."""
    task = "IsaacContrib-Navigation-Lidar"
    cfg = parse_env_cfg(task, device=device, num_envs=2)
    with launch_simulation(cfg), gym.make(task, cfg=cfg) as env, torch.inference_mode():
        obs, _ = env.reset()
        scene = env.unwrapped.scene
        robot = scene["robot"]
        dt = env.unwrapped.step_dt
        scan = obs["policy"]
        cloud = scene["lidar"].data
        assert scan.shape == (2, 360)
        assert scan.dtype == torch.float32 and scan.device == cloud.points.torch.device
        # The first pallet faces the base at x=2.6 m. At 10° the beam clears its edge
        # and reaches the striped barrier at x=6.1 m. Behind the robot the aisle is open.
        assert cloud.valid.torch[:, [0, 10]].all()
        assert torch.allclose(cloud.points.torch[:, 0, 0], scan.new_tensor(2.6), atol=0.01)
        assert torch.allclose(cloud.points.torch[:, 10, 0], scan.new_tensor(6.1), atol=0.01)
        assert not cloud.valid.torch[:, 180].any()
        assert not cloud.points.torch[:, 180].isfinite().any()
        assert torch.allclose(scan[:, [0, 90, 180]], scan.new_tensor([2.6, 2.1, 8.0]), atol=0.01)

        controller = GapFollower(device)
        for _ in range(30):
            actions = controller(obs["policy"])
            actions[1] = 0
            obs, reward, _, _, _ = env.step(actions)
        position = robot.data.root_link_pos_w.torch - scene.env_origins
        assert position[0, 0] > 1.0 and position[0, 1] > 0.2
        assert reward[0] > 0
        torch.testing.assert_close(reward[1], scan.new_tensor(-0.2 * dt))
        assert obs["policy"][0, 0] > 4.0
        # A retained observation must not change when the renderer reuses its point cloud.
        torch.testing.assert_close(scan[0, 0], scan.new_tensor(2.6), atol=0.01, rtol=0)
        torch.testing.assert_close(obs["policy"][1], scan[1], atol=1e-3, rtol=0)

        # The second base ignores the scan. The first should clear the same pallet.
        straight = scan.new_tensor([1.5, 0.0])
        for _ in range(50):
            actions = controller(obs["policy"])
            actions[1] = straight
            obs, reward, terminated, truncated, _ = env.step(actions)
            if terminated.any():
                break
        assert terminated.tolist() == [False, True] and not truncated.any()
        assert reward[1] < 0
        torch.testing.assert_close(obs["policy"][1], scan[1], atol=1e-3, rtol=0)
        assert robot.data.root_link_pos_w.torch[0, 0] - scene.env_origins[0, 0] > 3.4

        # Start just 0.44 m from the pallet. Turning back out of the entrance is not a recovery.
        stopped = torch.zeros_like(actions)
        pose = robot.data.root_link_pose_w.torch.clone()
        pose[:, :2] = scene.env_origins[:, :2] + scan.new_tensor([[2.16, 0.0], [21.8, 2.0]])
        pose[:, 3:] = scan.new_tensor([0.0, 0.0, 0.0, 1.0])
        robot.write_root_pose_to_sim_index(root_pose=pose)
        obs, _, _, _, _ = env.step(stopped)
        # From the second base the 170° ray hits the rack end at x=21, including the post.
        torch.testing.assert_close(cloud.points.torch[1, 170, 0], scan.new_tensor(-0.8), atol=0.005, rtol=0)
        for _ in range(100):
            actions = controller(obs["policy"])
            actions[1] = 0
            obs, _, terminated, _, _ = env.step(actions)
            if terminated.any():
                break
        assert not terminated.any()
        assert robot.data.root_link_pos_w.torch[0, 0] - scene.env_origins[0, 0] > 3.4

        # Zero speed isolates the terminal rewards. Both reach the line, but only one stays in the aisle.
        at_bay = robot.data.root_link_pose_w.torch.clone()
        at_bay[:, :2] = scene.env_origins[:, :2]
        at_bay[:, 0] += EXIT_X
        at_bay[1, 1] += 2.2
        robot.write_root_pose_to_sim_index(root_pose=at_bay)
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert terminated.all() and not truncated.any()
        assert env.unwrapped.termination_manager.get_term("reached_bay").all()
        torch.testing.assert_close(reward, scan.new_tensor([10.0, -10.0]))

        # Spinning in place after reset costs as much as stopping. The second arrives at the time limit.
        pose = robot.data.root_link_pose_w.torch.clone()
        pose[1, 0] += EXIT_X
        robot.write_root_pose_to_sim_index(root_pose=pose)
        env.unwrapped.episode_length_buf[1] = env.unwrapped.max_episode_length - 1
        _, reward, terminated, truncated, _ = env.step(scan.new_tensor([[0.0, 1.0], [0.0, 0.0]]))
        assert terminated.tolist() == [False, True] and truncated.tolist() == [False, True]
        torch.testing.assert_close(reward, scan.new_tensor([-0.2 * dt, 0.0]))

        # With the bonus disabled the same two endings keep only the original failure penalty.
        baseline = parse_env_cfg(task, overrides=["env.rewards.arrival.weight=0.0", "env.rewards.stall.weight=0.0"])
        env.unwrapped.reward_manager.set_term_cfg("arrival", baseline.rewards.arrival)
        robot.write_root_pose_to_sim_index(root_pose=at_bay)
        _, reward, _, _, _ = env.step(stopped)
        assert mdp.clean_arrival(env.unwrapped).tolist() == [True, False]
        torch.testing.assert_close(reward, scan.new_tensor([0.0, -10.0]))

        # Half the stall cost cancels progress at 0.1 m/s. Normal motion earns full progress.
        motion = scan.new_tensor([[0.1, 0.0], [1.0, 0.0]])
        _, reward, _, _, _ = env.step(motion)
        torch.testing.assert_close(reward, scan.new_tensor([0.0, dt]))
        env.unwrapped.episode_length_buf[1] = env.unwrapped.max_episode_length - 1
        _, reward, terminated, truncated, _ = env.step(stopped)
        assert not terminated.any() and truncated.tolist() == [False, True]
        torch.testing.assert_close(reward, scan.new_full((2,), -0.2 * dt))

        env.unwrapped.reward_manager.set_term_cfg("stall", baseline.rewards.stall)
        _, reward, _, _, _ = env.step(motion)
        torch.testing.assert_close(reward, motion[:, 0] * dt)
