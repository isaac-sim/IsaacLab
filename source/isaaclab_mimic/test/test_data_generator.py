# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the source demonstrations that :meth:`DataGenerator.generate` replays."""

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig

from isaaclab_mimic.datagen.data_generator import DataGenerator
from isaaclab_mimic.datagen.datagen_info import DatagenInfo
from isaaclab_mimic.datagen.datagen_info_pool import DataGenInfoPool

NUM_DEMOS = 3
NUM_SUBTASKS = 3
# The right eef is two subtasks ahead before the left eef finishes its first one.
SUBTASK_LENGTHS = {"left": 8, "right": 2}


def _replayed_demos(object_refs: dict[str, list[str]], per_subtask: bool, per_arm: bool) -> dict[str, list[int]]:
    """Generate one episode without a simulator and return the source demo each eef replays per subtask.

    ``cube_<i>`` is at the same place in the scene and in demo ``i`` and far away in the other demos, so the
    nearest neighbor for a subtask on ``cube_<i>`` is demo ``i``. The gripper actions hold the demo and its step.
    """
    cfg = MimicEnvCfg()
    cfg.datagen_config.generation_select_src_per_subtask = per_subtask
    cfg.datagen_config.generation_select_src_per_arm = per_arm
    for eef_name, refs in object_refs.items():
        cfg.subtask_configs[eef_name] = [
            SubTaskConfig(
                object_ref=object_ref,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 1},
                num_interpolation_steps=0,
            )
            for object_ref in refs
        ]
    steps = torch.arange(NUM_SUBTASKS * max(SUBTASK_LENGTHS.values()))
    near = torch.eye(4).repeat(len(steps), 1, 1)
    far = near.clone()
    far[:, 0, 3] = 10.0

    replayed = {eef_name: [None] * NUM_SUBTASKS for eef_name in object_refs}

    def target_eef_pose_to_action(
        target_eef_pose_dict: dict, gripper_action_dict: dict, action_noise_dict: dict, env_id: int
    ) -> torch.Tensor:
        for eef_name, gripper_action in gripper_action_dict.items():
            demo, step = gripper_action.tolist()
            replayed[eef_name][step // SUBTASK_LENGTHS[eef_name]] = demo
        return torch.zeros(1)

    env = Mock(device="cpu", cfg=cfg, target_eef_pose_to_action=target_eef_pose_to_action)
    env.get_object_poses.return_value = {f"cube_{i}": near[:1] for i in range(NUM_DEMOS)}
    env.get_robot_eef_pose.return_value = near[:1]

    pool = DataGenInfoPool(env, cfg, "cpu")
    for demo in range(NUM_DEMOS):
        pool.datagen_infos.append(
            DatagenInfo(
                eef_pose=dict.fromkeys(object_refs, near),
                object_poses={f"cube_{i}": near if i == demo else far for i in range(NUM_DEMOS)},
                target_eef_pose=dict.fromkeys(object_refs, near),
                gripper_action=dict.fromkeys(object_refs, torch.stack([torch.full_like(steps, demo), steps], dim=1)),
            )
        )
    for eef_name in object_refs:
        length = SUBTASK_LENGTHS[eef_name]
        pool.subtask_boundaries[eef_name] = [[(i * length, (i + 1) * length) for i in range(NUM_SUBTASKS)]] * NUM_DEMOS

    success_term = SimpleNamespace(func=lambda env: torch.tensor([True]), params={})
    # asyncio.run() would unset the event loop that other test modules in this process rely on
    with contextlib.closing(asyncio.new_event_loop()) as loop:
        loop.run_until_complete(DataGenerator(env, pool).generate(0, success_term, env_reset_queue=AsyncMock()))
    return replayed


LEFT = ["cube_0", "cube_1", "cube_2"]
RIGHT = ["cube_2", "cube_2", "cube_1"]


@pytest.mark.parametrize(
    ("object_refs", "per_subtask", "per_arm", "expected"),
    [
        # one eef: the first subtask's demo is kept, or every subtask gets its own nearest neighbor
        ({"left": LEFT}, False, False, {"left": [0, 0, 0]}),
        ({"left": LEFT}, True, False, {"left": [0, 1, 2]}),
        # two eefs: the first one to reach a subtask selects the demo for both, or each selects its own
        ({"left": LEFT, "right": RIGHT}, True, False, {"left": [0, 2, 1], "right": [0, 2, 1]}),
        ({"left": LEFT, "right": RIGHT}, True, True, {"left": [0, 1, 2], "right": [2, 2, 1]}),
    ],
)
def test_source_demo_selection_per_subtask_and_arm(
    object_refs: dict[str, list[str]], per_subtask: bool, per_arm: bool, expected: dict[str, list[int]]
) -> None:
    """``generation_select_src_per_subtask`` re-selects for every subtask, whether or not eefs share the demo."""
    assert _replayed_demos(object_refs, per_subtask, per_arm) == expected
