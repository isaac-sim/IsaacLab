# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contracts for scheduled observation faults."""

import json

import pytest
import torch

from isaaclab.test.utils import test_devices
from isaaclab.utils.faults import FaultModel, FaultModelCfg, FaultSpecCfg

pytestmark = pytest.mark.unit


def test_freeze_and_partial_reset():
    """A reset replaces only the selected environment's frozen reading, even for borrowed image data."""
    cfg = FaultModelCfg(faults=[FaultSpecCfg(kind="freeze", index_range=(1, 2))])
    model = FaultModel(cfg, num_envs=2, device="cpu")
    image = torch.arange(8, dtype=torch.float64).view(2, 1, 2, 2)
    model.reset()
    with torch.inference_mode():
        model(image)
    image.add_(10)
    torch.testing.assert_close(model(image)[0, ..., 1], torch.tensor([[1.0, 3.0]], dtype=image.dtype))
    model.advance()
    model.reset([0])
    expected = image.clone()
    expected[1, ..., 1] = torch.tensor([[5.0, 7.0]])
    torch.testing.assert_close(model(image), expected)
    torch.testing.assert_close(image, torch.arange(10, 18, dtype=torch.float64).view_as(image))


def test_dropout_window_and_recovery():
    """Onset, duration and recovery count control steps, independent of the number of reads."""
    cfg = FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", env_ids=[1], onset=1, duration=2, recovery=2)])
    model = FaultModel(cfg, num_envs=2, device="cpu")
    model.reset()
    for value in (6.0, 0.0, 0.0, 2.0, 4.0, 6.0):
        assert model.active.tolist() == [[False], [value != 6.0]]
        torch.testing.assert_close(model(torch.full((2,), 6.0)), torch.tensor([6.0, value]))
        model.advance()


@pytest.mark.parametrize("device", test_devices())
def test_schedule_replay_after_asynchronous_resets(device, tmp_path):
    """Changing the reset order must preserve per-episode draws and their recorded values."""
    cfg = FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", onset=(1, 100), duration=(2, 101))])
    model = FaultModel(cfg, num_envs=3, device=device, seed=13, log_dir=str(tmp_path))
    model.reset()
    first = model.onset.clone()
    model.reset(torch.tensor([2, 0], device=device))
    replay = FaultModel(cfg, num_envs=3, device=device, seed=13)
    replay.reset()
    replay.reset([0])
    replay.reset([1])
    replay.reset([2])
    for actual, expected in ((model.onset, replay.onset), (model.duration, replay.duration)):
        torch.testing.assert_close(actual[[0, 2]], expected[[0, 2]])
    assert not torch.equal(model.onset, first)
    torch.testing.assert_close(model.onset[1], first[1])
    header, initial, reset = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert header["model"]["faults"][0]["onset"] == [1, 100]
    assert initial["episode"] == [0, 0, 0]
    assert reset == {
        "seed": 13,
        "env_ids": [2, 0],
        "episode": [1, 1],
        "onset": model.onset[[2, 0]].tolist(),
        "duration": model.duration[[2, 0]].tolist(),
    }
    model.seed(13)
    model.reset()
    torch.testing.assert_close(model.onset, first)
    model.seed(14)
    model.reset()
    assert not torch.equal(model.onset, first)


def test_nominal_control(tmp_path):
    """A recorded null spec leaves readings and policy randomness untouched."""
    model = FaultModel(FaultModelCfg(), num_envs=2, device="cpu", log_dir=str(tmp_path))
    data = torch.randn(2, 3)
    state = torch.get_rng_state()
    model.reset()
    model.advance()
    torch.testing.assert_close(model(data), data)
    assert model.active.shape == (2, 0)
    assert torch.equal(torch.get_rng_state(), state)
    assert json.loads(next(tmp_path.glob("*.jsonl")).read_text())["model"]["faults"] == []


def test_invalid_schedule_and_components():
    """Invalid time ranges and silently truncated component slices would change the evaluation."""
    with pytest.raises(ValueError, match="duration"):
        FaultModel(FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", duration=(5, 2))]), 2, "cpu")
    model = FaultModel(FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", index_range=(1, 3))]), 2, "cpu")
    model.reset()
    with pytest.raises(ValueError, match="index_range"):
        model(torch.ones(2, 2))
