# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Population-Based Training checkpoint exchange between policies."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import yaml

pytest.importorskip("rl_games")

from isaaclab_rl.rl_games.pbt import pbt_utils  # noqa: E402

pytestmark = pytest.mark.kitless


def test_policies_read_back_tensor_objectives(tmp_path):
    # environments log the objective as a 0-d tensor, e.g. ``self.consecutive_successes.mean()``
    for policy_idx, objective in enumerate([0.25, 0.75]):
        _save(tmp_path, policy_idx, torch.tensor([objective, objective]).mean())
    with mock.patch("rl_games.algos_torch.torch_ext.time.sleep"):
        ckpts = pbt_utils.load_pbt_ckpts(str(tmp_path), 0, 2, 1)
    assert [ckpts[p]["true_objective"] for p in range(2)] == [0.25, 0.75]
    assert ckpts[1]["params"] == {"agent.params.config.gamma": 0.99}


def test_scalar_objectives_round_trip_unchanged(tmp_path):
    # plain int scores keep their type and exact value, including beyond float precision
    objectives = [2**53 + 1, 0.5]
    for policy_idx, objective in enumerate(objectives):
        _save(tmp_path, policy_idx, objective)
    with mock.patch("rl_games.algos_torch.torch_ext.time.sleep"):
        ckpts = pbt_utils.load_pbt_ckpts(str(tmp_path), 0, 2, 1)
    assert [ckpts[p]["true_objective"] for p in range(2)] == objectives
    assert isinstance(ckpts[0]["true_objective"], int)


def test_checkpoint_read_is_retried_from_the_start(tmp_path):
    _save(tmp_path, 0, 0.5)
    yaml_load = yaml.load
    calls = []

    def fail_once(stream, Loader):
        calls.append(stream)
        if len(calls) == 1:
            stream.read()
            raise OSError("transient network filesystem error")
        return yaml_load(stream, Loader=Loader)

    with mock.patch.object(pbt_utils.yaml, "load", fail_once), mock.patch("rl_games.algos_torch.torch_ext.time.sleep"):
        ckpts = pbt_utils.load_pbt_ckpts(str(tmp_path), 0, 1, 1)
    assert ckpts[0]["true_objective"] == 0.5


def _save(workspace, policy_idx: int, objective) -> None:
    policy_dir = workspace / f"{policy_idx:03d}"
    policy_dir.mkdir()
    algo = SimpleNamespace(frame=100, experiment_name="exp", get_full_state_weights=lambda: {})
    pbt_utils.save_pbt_checkpoint(str(policy_dir), objective, 1, algo, {"agent.params.config.gamma": 0.99})
