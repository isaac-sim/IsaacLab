# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contracts for scheduled observation faults."""

import json
from pathlib import Path

import pytest
import torch

from isaaclab.test.utils import test_devices
from isaaclab.utils.faults import FaultModel, FaultModelCfg, FaultSpecCfg

pytestmark = pytest.mark.unit


def test_freeze_and_partial_reset() -> None:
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


def test_dropout_window_and_recovery() -> None:
    """Onset, duration and recovery count control steps, independent of the number of reads."""
    cfg = FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", env_ids=[1], onset=1, duration=2, recovery=2)])
    model = FaultModel(cfg, num_envs=2, device="cpu")
    model.reset()
    for value in (6.0, 0.0, 0.0, 2.0, 4.0, 6.0):
        assert model.active.tolist() == [[False], [value != 6.0]]
        for _ in range(2):
            torch.testing.assert_close(model(torch.full((2,), 6.0)), torch.tensor([6.0, value]))
        model.advance()


def test_linear_drift_and_recovery() -> None:
    """Signed drift starts at one increment, then recovers from the final accumulated bias."""
    cfg = FaultModelCfg(faults=[FaultSpecCfg(kind="bias_drift", magnitude=-0.5, onset=1, duration=3, recovery=2)])
    model = FaultModel(cfg, num_envs=1, device="cpu")
    model.reset()
    for step, bias in enumerate((0.0, -0.5, -1.0, -1.5, -1.0, -0.5, 0.0)):
        reading = torch.tensor([float(step)])
        torch.testing.assert_close(model(reading), reading + bias)
        model.advance()


@pytest.mark.parametrize("device", test_devices())
def test_schedule_replay_after_asynchronous_resets(device: str, tmp_path: Path) -> None:
    """Reset order preserves draws. Explicit reseeds distinguish replays in the log."""
    cfg = FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", onset=(1, 100), duration=(2, 101))])
    model = FaultModel(cfg, num_envs=3, device=device, seed=13, log_dir=str(tmp_path))
    model.seed(13)
    model.reset()
    first = model.onset
    model.reset(torch.tensor([2, 0], device=device))
    replay = FaultModel(cfg, num_envs=3, device=device, seed=13)
    replay.reset()
    replay.reset([0])
    replay.reset([1])
    replay.reset([2])
    for actual, expected in ((model.onset, replay.onset), (model.duration, replay.duration)):
        torch.testing.assert_close(actual[[0, 2]], expected[[0, 2]])
    assert model.episode_count.tolist() == [1, 0, 1]
    torch.testing.assert_close(model.onset[1], first[1])
    model.seed(13)
    model.reset()
    torch.testing.assert_close(model.onset, first)
    model.seed(14)
    model.reset()
    fresh = FaultModel(cfg, num_envs=3, device=device, seed=14)
    fresh.reset()
    torch.testing.assert_close(model.onset, fresh.onset)
    torch.testing.assert_close(model.duration, fresh.duration)

    header, initial, reset, repeated, reseeded = [
        json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()
    ]
    assert header["model"]["faults"][0]["onset"] == [1, 100]
    assert initial["episode"] == [0, 0, 0]
    assert initial["restart"] == 1
    assert reset == {
        "seed": 13,
        "restart": 1,
        "env_ids": [2, 0],
        "episode": [1, 1],
        "onset": replay.onset[[2, 0]].tolist(),
        "duration": replay.duration[[2, 0]].tolist(),
    }
    assert repeated == {**initial, "restart": 2}
    assert reseeded["seed"] == 14
    assert reseeded["restart"] == 3


def test_schedule_inspection_cannot_change_faults_or_episode_numbers() -> None:
    """Editing inspection snapshots leaves active faults and subsequent reset bookkeeping intact."""
    model = FaultModel(FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", duration=1)]), 2, "cpu")
    model.reset()
    model.onset[0] = 2
    model.duration[1] = 0
    model.episode_count.fill_(99)
    torch.testing.assert_close(model(torch.ones(2)), torch.zeros(2))
    model.reset([1])
    assert model.episode_count.tolist() == [0, 1]


def test_nominal_control(tmp_path: Path) -> None:
    """A null spec records episode boundaries without changing readings or policy randomness."""
    model = FaultModel(FaultModelCfg(), num_envs=2, device="cpu", log_dir=str(tmp_path))
    data = torch.randn(2, 3)
    state = torch.get_rng_state()
    model.reset()
    model.advance()
    model.reset([1])
    torch.testing.assert_close(model(data), data)
    assert model.active.shape == (2, 0)
    assert torch.equal(torch.get_rng_state(), state)
    assert model.episode_count.tolist() == [0, 1]
    header, initial, reset = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert header["model"]["faults"] == []
    assert initial["episode"] == [0, 0]
    assert reset == {"seed": 0, "restart": 0, "env_ids": [1], "episode": [1], "onset": [[]], "duration": [[]]}


def test_invalid_schedule_and_components() -> None:
    """Invalid time ranges and silently truncated component slices would change the evaluation."""
    with pytest.raises(ValueError, match="duration"):
        FaultModel(FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", duration=(5, 2))]), 2, "cpu")
    model = FaultModel(FaultModelCfg(faults=[FaultSpecCfg(kind="dropout", index_range=(1, 3))]), 2, "cpu")
    model.reset()
    with pytest.raises(ValueError, match="index_range"):
        model(torch.ones(2, 2))
