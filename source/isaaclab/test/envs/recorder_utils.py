# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared assertions for action-state recorder integration tests."""

from collections.abc import Iterable

import torch
from torch.utils._pytree import tree_map

from isaaclab.envs import ManagerBasedEnv


def assert_initial_states(env: ManagerBasedEnv, state: dict, env_ids: Iterable[int]) -> None:
    """Check each episode against its row in a relative scene snapshot."""
    # Empty asset groups have no tensor fields to record.
    assets = {key: group for key, group in state.items() if group}
    for env_id in env_ids:
        recorded = env.recorder_manager.get_episode(env_id).get_initial_state()
        expected = tree_map(lambda value: value[env_id : env_id + 1], assets)
        torch.testing.assert_close(recorded, expected, atol=0.01, rtol=0.0)
