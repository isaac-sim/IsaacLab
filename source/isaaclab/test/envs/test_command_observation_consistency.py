# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for command consistency in reset and terminal observations."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.commands.commands_cfg import UniformPose2dCommandCfg, UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.pose_2d_command import UniformPose2dCommand
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.envs.mdp.observations import generated_commands
from isaaclab.managers import CommandManager, CommandTerm, ObservationGroupCfg, ObservationManager, ObservationTermCfg

pytestmark = pytest.mark.unit


class _Scene(dict):
    pass


class _AdvancingCommand(CommandTerm):
    """Custom command whose update advances internal state."""

    def __init__(self, env):
        self._env = env
        self.cfg = SimpleNamespace(resampling_time_range=(10.0, 10.0))
        self.metrics = {}
        self.time_left = torch.full((2,), 10.0)
        self.command_counter = torch.zeros(2, dtype=torch.long)
        self.value = torch.zeros(2, 1)

    @property
    def command(self) -> torch.Tensor:
        return self.value

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids):
        self.value[env_ids] = 0.0

    def _update_command(self):
        self.value += 1.0


@pytest.fixture
def fixture():
    env = object.__new__(ManagerBasedRLEnv)
    env._is_closed = True
    env.cfg = SimpleNamespace(
        decimation=1,
        sim=SimpleNamespace(render_interval=1, dt=0.02),
        compute_final_obs=True,
        events=True,
    )
    pos = torch.zeros(2, 3)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    heading = torch.zeros(2)
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=pos),
            root_quat_w=SimpleNamespace(torch=quat),
            heading_w=SimpleNamespace(torch=heading),
            default_root_pose=SimpleNamespace(torch=torch.zeros(2, 7)),
            root_lin_vel_b=SimpleNamespace(torch=torch.zeros(2, 3)),
            root_ang_vel_b=SimpleNamespace(torch=torch.zeros(2, 3)),
        )
    )

    def set_pose(ids, x, yaw):
        pos[ids, 0] = x
        heading[ids] = yaw
        quat[ids] = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])

    done = torch.zeros(2, dtype=torch.bool)
    before_reset = []
    after_reset = []
    pending = {}

    scene = _Scene(robot=robot)
    scene.num_envs = 2
    scene.env_origins = torch.zeros(2, 3)
    scene.write_data_to_sim = lambda: None
    scene.update = lambda **kwargs: None

    def restore(state, ids, is_relative=False):
        pending["pose"] = (ids, 3.0, -math.pi / 2)

    scene.reset_to = restore

    def forward():
        if "pose" in pending:
            set_pose(*pending.pop("pose"))

    def simulate(**kwargs):
        set_pose(slice(None), float(pos[0, 0]) + 1.0, math.pi / 2)

    env.scene = scene
    env.sim = SimpleNamespace(
        device="cpu",
        needs_visualization_step=False,
        is_playing=lambda: True,
        consume_reset_request=lambda: False,
        step=simulate,
        forward=forward,
    )
    env.sim.vis_marker_registry = SimpleNamespace(clear_debug_vis_callback=lambda term: None)
    env.extras = {}
    pose_cfg = UniformPose2dCommandCfg(
        asset_name="robot",
        simple_heading=False,
        resampling_time_range=(10.0, 10.0),
        ranges=UniformPose2dCommandCfg.Ranges(pos_x=(10.0, 10.0), pos_y=(2.0, 2.0), heading=(0.5, 0.5)),
        debug_vis=False,
    )
    ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(1.0, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-2.0, 2.0), heading=(0.5, 0.5)
    )
    velocity_cfg = UniformVelocityCommandCfg(
        asset_name="robot",
        heading_command=True,
        rel_heading_envs=1.0,
        rel_standing_envs=0.0,
        resampling_time_range=(10.0, 10.0),
        ranges=ranges,
    )
    standing_cfg = UniformVelocityCommandCfg(
        asset_name="robot",
        heading_command=True,
        rel_standing_envs=1.0,
        resampling_time_range=(10.0, 10.0),
        ranges=ranges,
    )
    manager = object.__new__(CommandManager)
    manager._env = env
    manager._terms = {
        "pose": UniformPose2dCommand(pose_cfg, env),
        "velocity": UniformVelocityCommand(velocity_cfg, env),
        "standing": UniformVelocityCommand(standing_cfg, env),
        "custom": _AdvancingCommand(env),
    }
    env.command_manager = manager

    def snapshot():
        return {name: term.command.clone() for name, term in manager._terms.items()}

    group = ObservationGroupCfg()
    group.concatenate_terms = False
    for name in manager._terms:
        setattr(group, name, ObservationTermCfg(func=generated_commands, params={"command_name": name}))
    env.observation_manager = ObservationManager({"policy": group}, env)

    def reset(ids):
        before_reset.append(snapshot())
        pending["pose"] = (ids, 4.0, math.pi / 2)
        manager.reset(ids)

    env._reset_idx = reset
    env.video_recorders = []
    env._physics_handles_decimation = False
    env._physics_handles_actions = False
    env._sim_step_counter = env.common_step_counter = 0
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.reset_buf = torch.zeros(2, dtype=torch.bool)

    def none(*args, **kwargs):
        pass

    env.recorder_manager = SimpleNamespace(
        record_pre_step=none,
        record_post_step=none,
        record_post_physics_decimation_step=none,
        record_pre_reset=lambda ids: before_reset.append(snapshot()),
        record_post_reset=lambda ids: after_reset.append(snapshot()),
    )
    env.action_manager = SimpleNamespace(process_action=none, apply_action=none)
    env.termination_manager = SimpleNamespace(
        compute=lambda: done, terminated=torch.zeros(2, dtype=torch.bool), time_outs=done
    )
    env.reward_manager = SimpleNamespace(compute=lambda **kwargs: torch.zeros(2))
    env.event_manager = SimpleNamespace(active_terms=[])

    return SimpleNamespace(
        env=env,
        manager=manager,
        terms=manager._terms,
        done=done,
        heading=heading,
        snapshot=snapshot,
        before_reset=before_reset,
        after_reset=after_reset,
        set_pose=set_pose,
    )


# Reset positions the robot at x=4 with yaw=pi/2; the goal is x=10, y=2, heading=0.5.
RESET_POSE = [[2.0, -6.0, 0.0, -1.0707963267948965], [2.0, -6.0, 0.0, -1.0707963267948965]]
RESET_HEADING = -1.0707963267948965


@pytest.mark.parametrize("mode", ["partial", "reset_to"])
def test_reset_observations_contain_current_commands(fixture, mode):
    env, terms = fixture.env, fixture.terms
    obs, _ = env.reset()
    torch.testing.assert_close(obs["policy"]["pose"], torch.tensor(RESET_POSE))
    torch.testing.assert_close(obs["policy"]["velocity"][:, 2], torch.full((2,), RESET_HEADING))
    torch.testing.assert_close(obs["policy"]["standing"], torch.zeros(2, 3))

    if mode == "partial":
        # Mark the untouched environment to verify that a partial reset preserves its command.
        terms["pose"].pos_command_b[1] = -123.0
        # Make the selected environment's commands stale to verify that the partial reset refreshes them.
        terms["pose"].pos_command_b[0] = -456.0
        terms["velocity"].vel_command_b[0, 2] = -456.0
        previous = fixture.snapshot()
        obs, _ = env.reset(env_ids=torch.tensor([0], dtype=torch.int32))
        torch.testing.assert_close(obs["policy"]["pose"][0], torch.tensor(RESET_POSE[0]))
        torch.testing.assert_close(obs["policy"]["velocity"][0, 2], torch.tensor(RESET_HEADING))
        torch.testing.assert_close(obs["policy"]["pose"][1], previous["pose"][1])
        torch.testing.assert_close(obs["policy"]["velocity"][1], previous["velocity"][1])
    elif mode == "reset_to":
        obs, _ = env.reset_to({}, None)
        # reset_to positions the robot at x=3 with yaw=-pi/2.
        torch.testing.assert_close(
            obs["policy"]["pose"],
            torch.tensor([[-2.0, 7.0, 0.0, 2.0707963267948966], [-2.0, 7.0, 0.0, 2.0707963267948966]]),
        )
        torch.testing.assert_close(obs["policy"]["velocity"][:, 2], torch.full((2,), 2.0707963267948966))
        torch.testing.assert_close(fixture.heading, torch.full((2,), -math.pi / 2))

    for name in ("pose", "velocity", "standing"):
        torch.testing.assert_close(fixture.after_reset[-1][name], obs["policy"][name])
    for term in terms.values():
        torch.testing.assert_close(term.time_left, torch.full((2,), 10.0))
    torch.testing.assert_close(terms["custom"].command, torch.zeros(2, 1))


@pytest.mark.parametrize("capture", [True, False])
def test_terminal_observations_contain_current_commands_without_advancing(fixture, capture):
    env, terms = fixture.env, fixture.terms
    env.reset()
    previous = fixture.snapshot()
    env.cfg.compute_final_obs = capture
    fixture.done[0] = True
    # The commands expire during this step; capturing terminal observations must not resample them.
    terms["pose"].time_left[1] = 0.01
    before_counter = {name: term.command_counter.clone() for name, term in terms.items()}
    fixture.before_reset.clear()

    obs, _, _, truncated, extras = env.step(torch.zeros(2, 1))

    assert truncated.tolist() == [True, False]
    # Recorders and resets still observe the previous command state.
    for recorded in fixture.before_reset:
        for name in previous:
            torch.testing.assert_close(recorded[name], previous[name])
    if capture:
        final = extras["final_obs"]["policy"]
        # At the terminal state, x=5 and yaw=pi/2: body coordinates are (2, -(10-5)).
        wrapped = -1.0707963267948965
        expected = torch.tensor([[2.0, -5.0, 0.0, -1.0707963267948965], [2.0, -5.0, 0.0, -1.0707963267948965]])
        torch.testing.assert_close(final["pose"], expected)
        torch.testing.assert_close(final["velocity"][:, 2], torch.full((2,), wrapped))
        torch.testing.assert_close(final["custom"], previous["custom"])
    else:
        assert "final_obs" not in extras

    # The normal command update happens exactly once per step.
    torch.testing.assert_close(terms["custom"].command[1], previous["custom"][1] + 1.0)
    assert terms["pose"].command_counter[0] == 1  # reset of the episode
    assert terms["pose"].command_counter[1] == before_counter["pose"][1] + 1
    assert terms["pose"].time_left[1] == pytest.approx(10.0)
    for name in ("velocity", "standing"):
        assert terms[name].command_counter[1] == before_counter[name][1]
    torch.testing.assert_close(obs["policy"]["pose"], torch.tensor(RESET_POSE))


def test_preview_restores_commands_when_observation_fails(fixture):
    env = fixture.env
    env.reset()
    previous = fixture.snapshot()
    timers = {name: term.time_left.clone() for name, term in fixture.terms.items()}
    rng = torch.get_rng_state()
    fixture.set_pose(slice(None), 5.0, 0.0)
    with pytest.raises(RuntimeError, match="observation failed"):
        with env.command_manager.preview_refresh():
            # Preview at x=5 with yaw=0.
            torch.testing.assert_close(
                fixture.terms["pose"].command,
                torch.tensor([[5.0, 2.0, 0.0, 0.5], [5.0, 2.0, 0.0, 0.5]]),
            )
            raise RuntimeError("observation failed")
    current = fixture.snapshot()
    for name in previous:
        torch.testing.assert_close(current[name], previous[name])
        torch.testing.assert_close(fixture.terms[name].time_left, timers[name])
    assert torch.equal(torch.get_rng_state(), rng)
