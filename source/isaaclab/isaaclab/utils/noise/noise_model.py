# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp

from ..string import string_to_callable

if TYPE_CHECKING:
    from . import noise_cfg

##
# Noise as functions.
##


def _move_params_to_device(cfg: noise_cfg.NoiseCfg, data: torch.Tensor, *names: str) -> None:
    """Move tensor-valued noise parameters onto the data device (once, on first call)."""
    for name in names:
        value = getattr(cfg, name)
        if isinstance(value, torch.Tensor) and value.device != data.device:
            setattr(cfg, name, value.to(data.device))


def _apply_noise(data: torch.Tensor, noise: torch.Tensor | float, operation: str) -> torch.Tensor:
    """Combine ``noise`` with ``data`` according to the configured operation."""
    if operation == "add":
        return data + noise
    if operation == "scale":
        return data * noise
    if operation == "abs":
        # always a new tensor: the noise may be a config parameter (e.g. the constant noise bias)
        return torch.zeros_like(data) + noise
    raise ValueError(f"Unknown operation in noise: {operation}")


def constant_noise(data: torch.Tensor, cfg: noise_cfg.ConstantNoiseCfg) -> torch.Tensor:
    """Applies a constant noise bias to a given data set.

    Args:
        data: The unmodified data set to apply noise to.
        cfg: The configuration parameters for constant noise.

    Returns:
        The data modified by the noise parameters provided.
    """
    _move_params_to_device(cfg, data, "bias")
    return _apply_noise(data, cfg.bias, cfg.operation)


def uniform_noise(data: torch.Tensor, cfg: noise_cfg.UniformNoiseCfg) -> torch.Tensor:
    """Applies a uniform noise to a given data set.

    Args:
        data: The unmodified data set to apply noise to.
        cfg: The configuration parameters for uniform noise.

    Returns:
        The data modified by the noise parameters provided.
    """

    if cfg.operation == "add" and not isinstance(cfg.n_min, torch.Tensor) and not isinstance(cfg.n_max, torch.Tensor):
        if cfg.n_min == 0.0 and cfg.n_max == 0.0:
            return data
    _move_params_to_device(cfg, data, "n_min", "n_max")
    noise = torch.rand_like(data) * (cfg.n_max - cfg.n_min) + cfg.n_min
    return _apply_noise(data, noise, cfg.operation)


def gaussian_noise(data: torch.Tensor, cfg: noise_cfg.GaussianNoiseCfg) -> torch.Tensor:
    """Applies a gaussian noise to a given data set.

    Args:
        data: The unmodified data set to apply noise to.
        cfg: The configuration parameters for gaussian noise.

    Returns:
        The data modified by the noise parameters provided.
    """

    _move_params_to_device(cfg, data, "mean", "std")
    noise = cfg.mean + cfg.std * torch.randn_like(data)
    return _apply_noise(data, noise, cfg.operation)


##
# Noise models as classes
##


class NoiseModel:
    """Base class for noise models."""

    def __init__(self, noise_model_cfg: noise_cfg.NoiseModelCfg, num_envs: int, device: str):
        """Initialize the noise model.

        Args:
            noise_model_cfg: The noise configuration to use.
            num_envs: The number of environments.
            device: The device to use for the noise model.
        """
        self._noise_model_cfg = noise_model_cfg
        self._num_envs = num_envs
        self._device = device

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Reset the noise model.

        This method can be implemented by derived classes to reset the noise model.
        This is useful when implementing temporal noise models such as random walk.

        Args:
            env_ids: The environment ids to reset the noise model for. Defaults to None,
                in which case all environments are considered.
            env_mask: Boolean mask of the environments to reset. Shape is (num_envs,). Takes precedence over
                ``env_ids`` and does not synchronize the device. Defaults to None.
        """
        pass

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """Apply the noise without modifying the input data.

        Implementations must use out-of-place operations or clone the input before modifying it.

        Args:
            data: The data to apply the noise to. Shape is (num_envs, ...).

        Returns:
            The data with the noise applied. Shape is the same as the input data.
        """
        return self._noise_model_cfg.noise_cfg.func(data, self._noise_model_cfg.noise_cfg)


class NoiseModelWithAdditiveBias(NoiseModel):
    """Noise model with an additive bias.

    The bias term is sampled from a the specified distribution on reset.
    """

    def __init__(self, noise_model_cfg: noise_cfg.NoiseModelWithAdditiveBiasCfg, num_envs: int, device: str):
        # initialize parent class
        super().__init__(noise_model_cfg, num_envs, device)
        # store the bias noise configuration
        self._bias_noise_cfg = noise_model_cfg.bias_noise_cfg
        self._bias = torch.zeros((num_envs, 1), device=self._device)
        # zeros that the bias noise is applied to on reset; the noise functions never modify their input
        self._zero_bias = torch.zeros_like(self._bias)
        self._num_components: int | None = None
        self._sample_bias_per_component = noise_model_cfg.sample_bias_per_component

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Reset the noise model.

        This method resets the bias term for the specified environments. Component-valued
        parameters of the built-in samplers defer sampling until the first observation establishes
        the component count. Scalar samplers keep their normal reset behavior.

        Args:
            env_ids: The environment ids to reset the noise model for. Defaults to None,
                in which case all environments are considered.
            env_mask: Boolean mask of the environments to reset. Shape is (num_envs,). Takes precedence over
                ``env_ids``. Defaults to None.
        """
        if self._sample_bias_per_component and self._num_components is None:
            # Only built-in samplers with a non-singleton component axis need the final shape.
            # Preserve scalar sampling and custom callback timing before the first observation.
            cfg = self._bias_noise_cfg
            func = string_to_callable(cfg.func) if isinstance(cfg.func, str) else cfg.func
            if func is constant_noise:
                params = (cfg.bias,)
            elif func is uniform_noise:
                params = (cfg.n_min, cfg.n_max)
            elif func is gaussian_noise:
                params = (cfg.mean, cfg.std)
            else:
                params = ()
            if any(isinstance(param, torch.Tensor) and param.ndim > 0 and param.shape[-1] != 1 for param in params):
                return
        if env_mask is not None:
            # sample every bias and keep the selected ones, so the mask is never compacted on the host
            bias = self._bias_noise_cfg.func(self._zero_bias, self._bias_noise_cfg)
            torch.where(wp.to_torch(env_mask)[:, None], bias, self._bias, out=self._bias)
            return
        # resolve the environment ids
        if env_ids is None:
            env_ids = slice(None)
        # sample a fresh bias; applying the noise to the previous bias would accumulate it for the "add" operation
        self._bias[env_ids] = self._bias_noise_cfg.func(self._zero_bias[env_ids], self._bias_noise_cfg)

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """Apply bias noise to the data.

        Args:
            data: The data to apply the noise to. Shape is (num_envs, ...).

        Returns:
            The data with the noise applied. Shape is the same as the input data.
        """
        if self._sample_bias_per_component and self._num_components is None:
            self._num_components = math.prod(data.shape[1:])
            self._bias = self._bias.repeat(1, self._num_components)
            self._zero_bias = torch.zeros_like(self._bias)
            self.reset()
        # Keep the environment axis fixed while broadcasting over observation components.
        bias_shape = data.shape if self._sample_bias_per_component else (self._num_envs,) + (1,) * (data.ndim - 1)
        return super().__call__(data) + self._bias.view(bias_shape)
