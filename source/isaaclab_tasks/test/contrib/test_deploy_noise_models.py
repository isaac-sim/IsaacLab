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
    """Each component gets its own noise within its range, held until its environment resets."""
    n_max = torch.tensor([0.01, 0.02, 0.03])
    model = _make_model(UniformNoiseCfg(n_min=-n_max, n_max=n_max, operation="add"), num_envs=64)
    model.reset()
    data = torch.zeros(64, 3)
    noise = model(data)
    assert (noise.abs() <= n_max).all()
    assert not torch.equal(noise[:, 0], noise[:, 1])
    torch.testing.assert_close(model(data), noise)

    model.reset([1, 2])
    resampled = model(data)
    assert (resampled.abs() <= n_max).all()
    torch.testing.assert_close(resampled[[0, 3]], noise[[0, 3]])
    assert not torch.equal(resampled[[1, 2]], noise[[1, 2]])


def test_non_additive_noise_is_rejected() -> None:
    """Only additive reset-held noise is supported."""
    cfg = ResetSampledConstantNoiseModelCfg(noise_cfg=UniformNoiseCfg(operation="scale"))
    with pytest.raises(ValueError, match="only supports 'add'"):
        cfg.validate()


def _make_model(noise_cfg: UniformNoiseCfg, num_envs: int) -> ResetSampledConstantNoiseModel:
    return instantiate(ResetSampledConstantNoiseModelCfg(noise_cfg=noise_cfg), num_envs=num_envs, device="cpu")
