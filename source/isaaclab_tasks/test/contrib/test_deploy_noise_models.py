# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the reset-sampled constant noise model of the deployment tasks."""

import pytest
import torch

from isaaclab.utils import instantiate
from isaaclab.utils.noise import UniformNoiseCfg

from isaaclab_tasks.contrib.deploy.mdp.noise_models import (
    ResetSampledConstantNoiseModel,
    ResetSampledConstantNoiseModelCfg,
)

pytestmark = pytest.mark.unit


def test_noise_is_sampled_per_component_and_held_until_reset() -> None:
    """Each component gets its own noise, which stays constant until its environment resets."""
    model = _make_model(UniformNoiseCfg(n_min=-0.01, n_max=0.01, operation="add"), num_envs=64)
    model.reset()
    data = torch.zeros(64, 3)
    noise = model(data)
    assert noise.abs().max() <= 0.01
    assert not torch.equal(noise[:, 0], noise[:, 1])
    assert not torch.equal(noise[:, 1], noise[:, 2])
    torch.testing.assert_close(model(data), noise)

    model.reset([1, 2])
    resampled = model(data)
    torch.testing.assert_close(resampled[[0, 3]], noise[[0, 3]])
    assert not torch.equal(resampled[[1, 2]], noise[[1, 2]])


def test_per_component_noise_range() -> None:
    """Tensor ranges bound each component separately."""
    n_max = torch.tensor([0.01, 0.02, 0.0])
    model = _make_model(UniformNoiseCfg(n_min=-n_max, n_max=n_max, operation="add"), num_envs=8)
    model.reset()
    data = torch.zeros(8, 3)
    noise = model(data)
    assert (noise.abs() <= n_max).all()
    model.reset([0, 5])
    assert (model(data).abs() <= n_max).all()


def test_scale_noise_scales_data() -> None:
    """The scale operation multiplies the data by the sampled factor instead of zeroing it."""
    model = _make_model(UniformNoiseCfg(n_min=0.9, n_max=1.1, operation="scale"), num_envs=8)
    model.reset()
    data = torch.full((8, 3), 2.0)
    noisy = model(data)
    assert ((noisy >= 1.8) & (noisy <= 2.2)).all()
    model.reset([3])
    noisy = model(data)
    assert ((noisy >= 1.8) & (noisy <= 2.2)).all()


def test_noise_follows_observation_shape_changes() -> None:
    """A later observation with a different shape gets noise of its own shape instead of broadcasting."""
    model = _make_model(UniformNoiseCfg(n_min=-0.01, n_max=0.01, operation="add"), num_envs=8)
    model.reset()
    assert model(torch.zeros(8, 2, 3)).shape == (8, 2, 3)
    data = torch.zeros(8, 3)
    noise = model(data)
    assert noise.shape == (8, 3)
    assert noise.abs().max() <= 0.01
    torch.testing.assert_close(model(data), noise)
    model.reset([4])
    assert model(data).shape == (8, 3)


def _make_model(noise_cfg: UniformNoiseCfg, num_envs: int) -> ResetSampledConstantNoiseModel:
    return instantiate(ResetSampledConstantNoiseModelCfg(noise_cfg=noise_cfg), num_envs=num_envs, device="cpu")
