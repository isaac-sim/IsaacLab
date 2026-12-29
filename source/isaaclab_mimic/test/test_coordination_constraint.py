# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the timing of coordinated subtasks in the Mimic data generator.

``DataGenerator.generate`` is driven with a fake two-arm environment, so the generator's own scheduling runs
unmodified without a simulator. The source demonstration stores its time step in the x position of every
end-effector target and the fake environment records the targets it is asked to reach, so a test reads off which
source step each arm is commanded on every environment step.
"""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from isaaclab.envs import MimicEnvCfg, SubTaskConfig, SubTaskConstraintConfig, SubTaskConstraintType
from isaaclab.utils.datasets import EpisodeData

from isaaclab_mimic.datagen.data_generator import DataGenerator
from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool

NUM_SOURCE_STEPS = 30
OBJECT_NAME = "object"


class _FakeTwoArmEnv:
    """Environment that reports fixed poses and records the source step of every commanded target."""

    device = "cpu"

    def __init__(self, cfg: MimicEnvCfg):
        self.cfg = cfg
        self.commanded_source_steps: list[dict[str, float]] = []
        self.recorder_manager = SimpleNamespace(
            reset=lambda env_ids=None: None, set_success_to_episodes=lambda env_ids, success: None
        )
        self.scene = SimpleNamespace(get_state=lambda is_relative: {})

    def actions_to_gripper_actions(self, actions):
        return {eef_name: actions[:, :1] for eef_name in self.cfg.subtask_configs}

    def get_object_poses(self, env_ids=None):
        return {OBJECT_NAME: torch.eye(4).unsqueeze(0)}

    def get_robot_eef_pose(self, eef_name, env_ids=None):
        return torch.eye(4).unsqueeze(0)

    def target_eef_pose_to_action(self, target_eef_pose_dict, gripper_action_dict, action_noise_dict, env_id):
        self.commanded_source_steps.append({name: pose[0, 3].item() for name, pose in target_eef_pose_dict.items()})
        return torch.zeros(2)

    def step(self, action):
        pass


def _two_arm_cfg(eef_names, num_interpolation_steps, synchronize_start) -> MimicEnvCfg:
    """Two arms with two subtasks each, whose second subtasks are coordinated."""
    cfg = MimicEnvCfg()
    cfg.subtask_configs = {
        eef_name: [
            SubTaskConfig(subtask_term_signal=f"{eef_name}_reach", num_interpolation_steps=0, action_noise=0.0),
            SubTaskConfig(
                object_ref=OBJECT_NAME,
                num_interpolation_steps=num_interpolation_steps[eef_name],
                action_noise=0.0,
            ),
        ]
        for eef_name in eef_names
    }
    cfg.task_constraint_configs = [
        SubTaskConstraintConfig(
            eef_subtask_constraint_tuple=[("left", 1), ("right", 1)],
            constraint_type=SubTaskConstraintType.COORDINATION,
            coordination_synchronize_start=synchronize_start,
        )
    ]
    return cfg


def _source_episode(first_subtask_lengths) -> EpisodeData:
    """Source demonstration in which the first subtask of each arm lasts ``first_subtask_lengths[arm]`` steps."""
    poses = torch.eye(4).repeat(NUM_SOURCE_STEPS, 1, 1)
    poses[:, 0, 3] = torch.arange(NUM_SOURCE_STEPS)
    term_signals = {}
    for eef_name, length in first_subtask_lengths.items():
        term_signals[f"{eef_name}_reach"] = (torch.arange(NUM_SOURCE_STEPS) >= length - 1).float()
    episode = EpisodeData()
    episode.data = {
        "actions": torch.zeros(NUM_SOURCE_STEPS, 2),
        "obs": {
            "datagen_info": {
                "eef_pose": {eef_name: poses.clone() for eef_name in first_subtask_lengths},
                "target_eef_pose": {eef_name: poses.clone() for eef_name in first_subtask_lengths},
                "object_pose": {OBJECT_NAME: torch.eye(4).repeat(NUM_SOURCE_STEPS, 1, 1)},
                "subtask_term_signals": term_signals,
            }
        },
    }
    return episode


async def _generate(cfg: MimicEnvCfg, episode: EpisodeData) -> list[dict[str, float]]:
    """Generate one demonstration and return the source step commanded to each arm on every environment step."""
    env = _FakeTwoArmEnv(cfg)
    info_pool = DataGenInfoPool(env, cfg, env.device)
    await info_pool.add_episode(episode)
    reset_queue: asyncio.Queue = asyncio.Queue()

    async def serve_resets():
        while True:
            await reset_queue.get()
            reset_queue.task_done()

    reset_server = asyncio.ensure_future(serve_resets())
    try:
        await DataGenerator(env, info_pool).generate(
            env_id=0,
            success_term=SimpleNamespace(func=lambda env: [False], params={}),
            env_reset_queue=reset_queue,
            export_demo=False,
        )
    finally:
        reset_server.cancel()
    return env.commanded_source_steps


@pytest.mark.parametrize(
    "eef_names, first_subtask_lengths, num_interpolation_steps, synchronize_start",
    [
        # identical arms reach their synchronous steps on the same step
        (("right", "left"), {"left": 8, "right": 8}, {"left": 5, "right": 5}, False),
        # the right arm waits at the first action of its coordinated subtask for the left arm
        (("left", "right"), {"left": 6, "right": 12}, {"left": 3, "right": 0}, False),
        # the left arm waits for the right arm to start its coordinated subtask
        (("left", "right"), {"left": 6, "right": 12}, {"left": 0, "right": 0}, True),
    ],
)
def test_coordinated_subtasks_run_in_step(eef_names, first_subtask_lengths, num_interpolation_steps, synchronize_start):
    """Coordinated arms replay their synchronous steps together and end on the same step."""
    cfg = _two_arm_cfg(eef_names, num_interpolation_steps, synchronize_start)

    # a loop of its own, so that the current event loop of other tests in the session stays as it is
    event_loop = asyncio.new_event_loop()
    try:
        commanded_source_steps = event_loop.run_until_complete(_generate(cfg, _source_episode(first_subtask_lengths)))
    finally:
        event_loop.close()

    # the synchronous steps are the source steps of the shorter coordinated subtask, which starts last
    first_synchronous_step = max(first_subtask_lengths.values())
    synchronous = [
        steps
        for steps in commanded_source_steps
        if all(step.is_integer() and step >= first_synchronous_step for step in steps.values())
    ]
    assert len(synchronous) >= NUM_SOURCE_STEPS - first_synchronous_step
    assert all(steps["left"] == steps["right"] for steps in synchronous)
    assert synchronous[-1] == {"left": NUM_SOURCE_STEPS - 1, "right": NUM_SOURCE_STEPS - 1}
