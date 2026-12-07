# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Simulator-free checks for Mimic generation and its attempt limits."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from isaaclab.envs import (
    MimicEnvCfg,
    SubTaskConfig,
    SubTaskConstraintConfig,
    SubTaskConstraintCoordinationScheme,
    SubTaskConstraintType,
)
from isaaclab.utils.datasets import DatasetExportMode, EpisodeRecorder, EpisodeRecorderCfg

from isaaclab_mimic.datagen import generation
from isaaclab_mimic.datagen.data_generator import DataGenerator

pytestmark = [pytest.mark.unit, pytest.mark.kitless]

FUSE_STEPS = 40


class _Fuse(Exception):
    """Raised by the fake environment once the loop has run for longer than any test expects."""


def _run(
    outcomes,
    *,
    max_num_failures,
    generation_num_trials=3,
    generation_guarantee=True,
    num_envs=1,
    attempts_per_step=1,
):
    """Run ``env_loop`` over scripted attempt outcomes; return how it ended and the final counters.

    ``attempts_per_step`` is how many of the ``num_envs`` generators finish an attempt on the same
    step, which is what decides whether the bound is read before or after the extra attempts land.

    Returns:
        A tuple ``(how, num_success, num_failures, num_attempts)`` where ``how`` is ``"exited"`` if
        the loop returned on its own and ``"fuse"`` if it was still running after ``FUSE_STEPS``.
    """
    generation.num_success = generation.num_failures = generation.num_attempts = 0
    loop = asyncio.get_event_loop()
    action_queue: asyncio.Queue = asyncio.Queue()
    reset_queue: asyncio.Queue = asyncio.Queue()
    for env_id in range(num_envs):
        action_queue.put_nowait((env_id, torch.zeros(7)))
    scripted = iter(outcomes)
    steps = {"n": 0}

    def step(actions):
        steps["n"] += 1
        if steps["n"] > FUSE_STEPS:
            raise _Fuse(f"env_loop still running after {FUSE_STEPS} steps")
        for _ in range(attempts_per_step):
            if next(scripted):
                generation.num_success += 1
            else:
                generation.num_failures += 1
            generation.num_attempts += 1
        for env_id in range(num_envs):
            action_queue.put_nowait((env_id, torch.zeros(7)))

    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        action_space=SimpleNamespace(shape=(num_envs, 7)),
        step=step,
        reset=lambda env_ids=None: None,
        close=lambda: None,
        sim=SimpleNamespace(is_stopped=lambda: False, consume_reset_request=lambda: False),
        obs_buf={"policy": torch.zeros(num_envs, 1)},
        action_manager=SimpleNamespace(action=torch.zeros(num_envs, 7), active_terms=[]),
        scene=SimpleNamespace(get_state=lambda **kw: {"position": torch.full((num_envs, 1), float(steps["n"]))}),
        cfg=SimpleNamespace(
            datagen_config=SimpleNamespace(
                generation_guarantee=generation_guarantee,
                generation_num_trials=generation_num_trials,
                max_num_failures=max_num_failures,
            )
        ),
    )
    recorder = EpisodeRecorder(EpisodeRecorderCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE), num_envs, "cpu")
    try:
        generation.env_loop(env, reset_queue, action_queue, None, loop, recorder=recorder)
        how = "exited"
    except _Fuse:
        how = "fuse"
    episode = recorder.get_episode(0)
    assert len(episode.data["actions"]) == min(steps["n"], FUSE_STEPS + 1)
    torch.testing.assert_close(
        episode.data["states"]["position"][:, 0], torch.arange(1, min(steps["n"], FUSE_STEPS) + 1).float()
    )
    return how, generation.num_success, generation.num_failures, generation.num_attempts


@pytest.mark.parametrize(("num_envs", "attempts_per_step", "expected_failures"), [(1, 1, 5), (4, 1, 5), (4, 4, 8)])
def test_failure_cap_stops_a_run_that_never_succeeds(num_envs, attempts_per_step, expected_failures):
    """Stop at the cap, counting attempts that complete together on the step that crosses it."""
    how, succ, fail, attempts = _run(
        [False] * 100, max_num_failures=5, num_envs=num_envs, attempts_per_step=attempts_per_step
    )
    assert how == "exited"
    assert (succ, fail, attempts) == (0, expected_failures, expected_failures)


def test_no_cap_by_default_keeps_the_success_guarantee():
    """``None`` means what the guarantee always meant: keep going until enough demos succeed."""
    how, _, fail, _ = _run([False] * 100, max_num_failures=None)
    assert how == "fuse"
    assert fail == FUSE_STEPS


def test_enough_successes_still_end_the_run_first():
    outcomes = [False, True, False, True, True] + [False] * 50
    how, succ, fail, _ = _run(outcomes, max_num_failures=100, generation_num_trials=3)
    assert how == "exited"
    assert (succ, fail) == (3, 2)


def test_cap_reached_before_enough_successes_ends_the_run():
    outcomes = [False, True, False, True, False, False] + [True] * 50
    how, succ, fail, _ = _run(outcomes, max_num_failures=4, generation_num_trials=3)
    assert how == "exited"
    assert (succ, fail) == (2, 4)


def test_attempt_based_termination_is_unchanged():
    """With the guarantee off the run stops on ``generation_num_trials`` attempts, cap or no cap.

    A cap of 3 against 10 requested attempts is the case that matters: the fixed-attempt contract
    says the run delivers the attempts it was asked for, so the cap must not end it at 3.
    """
    how, _, _, attempts = _run([False] * 100, max_num_failures=3, generation_num_trials=10, generation_guarantee=False)
    assert how == "exited"
    assert attempts == 10


def _generate_pair(constraint_type, starts, length):
    """Record both arms' commands through a constrained middle subtask."""
    pair = SubTaskConstraintConfig(
        eef_subtask_constraint_tuple=[("left", 1), ("right", 1)],
        constraint_type=constraint_type,
        coordination_scheme=SubTaskConstraintCoordinationScheme.TRANSFORM,
        coordination_scheme_pos_noise_scale=0.01,
        coordination_scheme_rot_noise_scale=0.01,
    )
    cfg = MimicEnvCfg(task_constraint_configs=[pair])
    cfg.subtask_configs = {
        name: [SubTaskConfig(object_ref=obj, num_interpolation_steps=0) for obj in (None, "box", None)]
        for name in starts
    }
    # The source gripper values identify each arm's step independently of the pose transform.
    poses = torch.eye(4).repeat(9, 1, 1)
    poses[:, 0, 3] = torch.arange(9)
    demo = SimpleNamespace(
        eef_pose=dict.fromkeys(starts, poses),
        target_eef_pose=dict.fromkeys(starts, poses),
        object_poses={"box": torch.eye(4).repeat(9, 1, 1)},
        gripper_action=dict.fromkeys(starts, torch.arange(9.0)[:, None]),
    )
    pool = SimpleNamespace(
        asyncio_lock=None,
        datagen_infos=[demo],
        subtask_boundaries={name: [[(0, i), (i, i + length), (i + length, 9)]] for name, i in starts.items()},
    )
    box = torch.eye(4)
    box[1, 3] = 1.0
    commands = []

    def record(target_eef_pose_dict, gripper_action_dict, action_noise_dict, env_id):
        commands.append((target_eef_pose_dict, gripper_action_dict))
        assert len(commands) < FUSE_STEPS
        return torch.zeros(2)

    env = Mock(cfg=cfg, device="cpu", target_eef_pose_to_action=record)
    env.get_robot_eef_pose.return_value = torch.eye(4)[None]
    env.get_object_poses.return_value = {"box": box[None]}
    success = SimpleNamespace(func=lambda env: [False], params={})
    recorder = EpisodeRecorder(EpisodeRecorderCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE), 1, env.device)
    generator = DataGenerator(env, recorder, src_demo_datagen_info_pool=pool)
    asyncio.get_event_loop().run_until_complete(
        generator.generate(0, success, env_reset_queue=AsyncMock(), export_demo=False)
    )

    return commands, poses, box


def test_sequential_subtasks_resume_after_the_held_waypoint():
    commands, _, _ = _generate_pair(SubTaskConstraintType.SEQUENTIAL, {"right": 4, "left": 4}, 3)
    # The right arm holds step 4 while the left executes steps 4–6, then continues with step 5.
    assert [actions["right"].item() for _, actions in commands[5:]] == [4, 4, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("left_start, length", [(4, 3), (2, 1)])
def test_coordinated_subtasks_share_motion_and_finish_together(left_start: int, length: int) -> None:
    """Both arms must execute their entire shared segment together, even when one waits on its only action."""
    starts = {"right": 4, "left": left_start}
    commands, poses, box = _generate_pair(SubTaskConstraintType.COORDINATION, starts, length)
    # The first subtask prepends the initial robot pose. The right arm reaches the shared segment last.
    for offset in range(length + 1):
        targets, actions = commands[1 + starts["right"] + offset]
        for name, start in starts.items():
            assert actions[name].item() == start + offset
        if offset < length:
            left = targets["left"] @ torch.linalg.inv(poses[left_start + offset])
            right = targets["right"] @ torch.linalg.inv(poses[starts["right"] + offset])
            torch.testing.assert_close(left, right)
            torch.testing.assert_close(left, box, rtol=0, atol=0.02)
