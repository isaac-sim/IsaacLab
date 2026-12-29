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
from collections.abc import Sequence
from types import SimpleNamespace
from typing import ClassVar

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

    device: ClassVar[str] = "cpu"

    def __init__(self, cfg: MimicEnvCfg) -> None:
        self.cfg = cfg
        self.commanded_source_steps: list[dict[str, float]] = []
        self.recorder_manager = SimpleNamespace(
            reset=lambda env_ids=None: None, set_success_to_episodes=lambda env_ids, success: None
        )
        self.scene = SimpleNamespace(get_state=lambda is_relative: {})

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        return {eef_name: actions[:, :1] for eef_name in self.cfg.subtask_configs}

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        return {OBJECT_NAME: torch.eye(4).unsqueeze(0)}

    def get_robot_eef_pose(self, eef_name: str, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        return torch.eye(4).unsqueeze(0)

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict[str, torch.Tensor],
        gripper_action_dict: dict[str, torch.Tensor],
        action_noise_dict: dict[str, float] | None,
        env_id: int,
    ) -> torch.Tensor:
        self.commanded_source_steps.append({name: pose[0, 3].item() for name, pose in target_eef_pose_dict.items()})
        return torch.zeros(2)

    def step(self, action: torch.Tensor) -> None:
        pass


def _two_arm_cfg(
    eef_names: tuple[str, ...],
    num_interpolation_steps: dict[str, int],
    synchronize_start: bool,
    coordinated_subtask_is_last: bool = True,
) -> MimicEnvCfg:
    """Two arms whose second subtasks are coordinated, optionally followed by a third subtask."""
    cfg = MimicEnvCfg()
    cfg.subtask_configs = {}
    for eef_name in eef_names:
        cfg.subtask_configs[eef_name] = [
            SubTaskConfig(subtask_term_signal=f"{eef_name}_reach", num_interpolation_steps=0, action_noise=0.0),
            SubTaskConfig(
                object_ref=OBJECT_NAME,
                subtask_term_signal=None if coordinated_subtask_is_last else f"{eef_name}_together",
                num_interpolation_steps=num_interpolation_steps[eef_name],
                action_noise=0.0,
            ),
        ]
        if not coordinated_subtask_is_last:
            cfg.subtask_configs[eef_name].append(SubTaskConfig(num_interpolation_steps=0, action_noise=0.0))
    cfg.task_constraint_configs = [
        SubTaskConstraintConfig(
            eef_subtask_constraint_tuple=[("left", 1), ("right", 1)],
            constraint_type=SubTaskConstraintType.COORDINATION,
            coordination_synchronize_start=synchronize_start,
        )
    ]
    return cfg


def _source_episode(
    first_subtask_lengths: dict[str, int], coordinated_subtask_length: int | None = None
) -> EpisodeData:
    """Source demonstration in which the first subtask of each arm lasts ``first_subtask_lengths[arm]`` steps.

    The coordinated subtask lasts ``coordinated_subtask_length`` steps, or to the end of the demonstration.
    """
    poses = torch.eye(4).repeat(NUM_SOURCE_STEPS, 1, 1)
    poses[:, 0, 3] = torch.arange(NUM_SOURCE_STEPS)
    term_signals = {}
    for eef_name, length in first_subtask_lengths.items():
        term_signals[f"{eef_name}_reach"] = (torch.arange(NUM_SOURCE_STEPS) >= length - 1).float()
        if coordinated_subtask_length is not None:
            last_coordinated_step = length + coordinated_subtask_length - 1
            term_signals[f"{eef_name}_together"] = (torch.arange(NUM_SOURCE_STEPS) >= last_coordinated_step).float()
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

    async def serve_resets() -> None:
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


def _run_generation(cfg: MimicEnvCfg, episode: EpisodeData) -> list[dict[str, float]]:
    """Run :func:`_generate` on a loop of its own, so that the current event loop of other tests stays as it is."""
    event_loop = asyncio.new_event_loop()
    try:
        return event_loop.run_until_complete(_generate(cfg, episode))
    finally:
        event_loop.close()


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
def test_coordinated_subtasks_run_in_step(
    eef_names: tuple[str, ...],
    first_subtask_lengths: dict[str, int],
    num_interpolation_steps: dict[str, int],
    synchronize_start: bool,
) -> None:
    """Coordinated arms replay their synchronous steps together and end on the same step."""
    cfg = _two_arm_cfg(eef_names, num_interpolation_steps, synchronize_start)

    commanded_source_steps = _run_generation(cfg, _source_episode(first_subtask_lengths))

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


@pytest.mark.parametrize("synchronize_start", [False, True])
def test_one_action_coordinated_subtask_waits_for_the_other_arm(synchronize_start: bool) -> None:
    """An arm that reaches a one-action coordinated subtask first holds that action until the other arm arrives."""
    no_interpolation = {"left": 0, "right": 0}
    cfg = _two_arm_cfg(("left", "right"), no_interpolation, synchronize_start, coordinated_subtask_is_last=False)
    # the coordinated action is source step 6 for the left arm and source step 12 for the right arm
    episode = _source_episode({"left": 6, "right": 12}, coordinated_subtask_length=1)

    commanded_source_steps = _run_generation(cfg, episode)

    left_steps = [steps["left"] for steps in commanded_source_steps]
    right_steps = [steps["right"] for steps in commanded_source_steps]
    # the left arm holds its coordinated action while the right arm finishes its first subtask
    hold = left_steps.index(6.0)
    assert left_steps[hold : hold + 7] == [6.0] * 7
    assert right_steps[hold : hold + 7] == [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    # both arms then go on with their last subtasks
    assert (left_steps[hold + 7], right_steps[hold + 7]) == (7.0, 13.0)
    assert commanded_source_steps[-1] == {"left": NUM_SOURCE_STEPS - 1, "right": NUM_SOURCE_STEPS - 1}
