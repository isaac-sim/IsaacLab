# Copyright (c) 2026-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers for the in-hand reorientation task family.

The hand-over task also uses these, as it already builds on this package's MDP terms.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_from_angle_axis, quat_mul
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation


GOAL_MARKER_OFFSET = (-0.08, -0.09, 0.06)
"""Goal-cube display offset from the in-hand position [m], beside the hand in the recording view."""

VISUALIZER_CFG = VisualizerCfg(
    eye=(0.995, -0.80, 0.85),
    lookat=(0.375, -0.28, 0.53),
    focal_length=35.0,
    cameras=[TrackingCameraCfg(eye=(0.62, -0.80, 0.85), lookat=(0.0, -0.28, 0.53), focal_length=35.0)],
)
"""Recording view of an environment in the 50-environment play grid."""

CAMERA_VISUALIZER_CFG = VisualizerCfg(
    eye=(1.62, -1.80, 0.85),
    lookat=(1.0, -1.28, 0.53),
    focal_length=35.0,
    cameras=[TrackingCameraCfg(eye=(0.62, -0.80, 0.85), lookat=(0.0, -0.28, 0.53), focal_length=35.0)],
)
"""Recording view of an environment in the camera tasks' 64-environment play grid."""


class EpisodeErrorRecorder:
    """Record the minimum physical error reached in each episode.

    The recorder deliberately contains no success threshold. This keeps the
    measured task error separate from the policy that converts it to a success
    result.
    """

    def __init__(self, num_envs: int, device: str | torch.device):
        """Initialize per-environment error buffers.

        Args:
            num_envs: Number of parallel environments.
            device: Device on which to store the buffers.
        """
        self.minimum_error = torch.full((num_envs,), torch.inf, device=device)
        self._has_sample = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._updated = False

    def update(self, error: torch.Tensor) -> None:
        """Record one error sample for every environment.

        Args:
            error: Per-environment physical errors, in task-defined units.

        Raises:
            ValueError: If :paramref:`error` does not match the recorder shape.
        """
        if error.shape != self.minimum_error.shape:
            raise ValueError(f"Expected error shape {self.minimum_error.shape}, got {error.shape}.")
        finite = torch.isfinite(error)
        # non-finite samples keep the running minimum; boolean advanced indexing would
        # force a host synchronization every step, so substitute-and-minimum instead
        torch.minimum(self.minimum_error, torch.where(finite, error, self.minimum_error), out=self.minimum_error)
        self._has_sample |= finite
        self._updated = True

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> dict[str, torch.Tensor]:
        """Summarize and clear completed episodes.

        Args:
            env_ids: Environments whose episodes completed, or ``None`` for all.

        Returns:
            Mean, median, and 90th-percentile episode-minimum errors as 0-dim
            device tensors, so logging them does not force a host
            synchronization in the reset path. Environments without a sample
            are excluded. The result is empty before the first :meth:`update`,
            and its values are NaN when none of the selected environments has
            a sample.
        """
        if env_ids is None:
            env_ids = slice(None)
        statistics = {}
        if self._updated:
            values = torch.where(self._has_sample[env_ids], self.minimum_error[env_ids], torch.nan)
            statistics = {
                "mean": values.nanmean(),
                "median": values.nanmedian(),
                "p90": torch.nanquantile(values, 0.9),
            }
        index_fill_(self.minimum_error, env_ids, torch.inf)
        index_fill_(self._has_sample, env_ids, False)
        return statistics


def sample_joint_positions_within_limits(
    default_position: torch.Tensor,
    limits: torch.Tensor,
    noise_scale: float,
) -> torch.Tensor:
    """Sample reset positions between each joint's default position and limits.

    Args:
        default_position: Default joint positions [m or rad, depending on joint type], shape ``(..., J)``.
        limits: Lower and upper joint-position limits [m or rad, depending on joint type], shape ``(..., J, 2)``.
        noise_scale: Dimensionless interpolation scale from the default position toward the sampled limits.

    Returns:
        Sampled joint positions [m or rad, depending on joint type], shape ``(..., J)``.

    Raises:
        ValueError: If :paramref:`noise_scale` is outside ``[0, 1]``.
    """
    if not 0.0 <= noise_scale <= 1.0:
        raise ValueError(f"Expected noise_scale in [0, 1], got {noise_scale}.")
    position_sample = math_utils.sample_uniform(
        -1.0,
        1.0,
        default_position.shape,
        device=default_position.device,
    )
    position_fraction = 0.5 * (position_sample + 1.0)
    position_delta = limits[..., 0] - default_position
    position_delta = position_delta + (limits[..., 1] - limits[..., 0]) * position_fraction
    joint_position = default_position + noise_scale * position_delta
    return torch.clamp(joint_position, min=limits[..., 0], max=limits[..., 1])


@torch.jit.script
def randomize_rotation(
    rand0: torch.Tensor, rand1: torch.Tensor, x_unit_tensor: torch.Tensor, y_unit_tensor: torch.Tensor
) -> torch.Tensor:
    """Compose ``[-pi, pi]``-scaled random X- and Y-axis rotations into ``(x, y, z, w)`` quaternions.

    Args:
        rand0: Rotation amounts about the X axis in ``[-1, 1]``, scaled to ``[-pi, pi]`` [rad].
        rand1: Rotation amounts about the Y axis in ``[-1, 1]``, scaled to ``[-pi, pi]`` [rad].
        x_unit_tensor: Per-sample X axis, shape ``(count, 3)``.
        y_unit_tensor: Per-sample Y axis, shape ``(count, 3)``.

    Returns:
        Composed ``(x, y, z, w)`` unit quaternions, shape ``(count, 4)``.
    """
    return quat_mul(
        quat_from_angle_axis(rand0 * np.pi, x_unit_tensor), quat_from_angle_axis(rand1 * np.pi, y_unit_tensor)
    )


def resolve_actuated_tendons(
    hand: Articulation,
    tendon_names: Sequence[str],
    num_envs: int,
    device: str,
    position_limits: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve a hand's actuated tendons and the limits its command is unscaled against.

    A tendon has its own index space, so the indices come from :meth:`find_fixed_tendons` rather
    than from the joint order. The commandable span is stated by the configuration because no
    runtime accessor reports it on both backends -- the tendons carry no position limit of their
    own, and what bounds the command is the actuator's control range.

    Args:
        hand: Articulation carrying the tendons.
        tendon_names: Names of the tendons the task commands, in action order.
        num_envs: Number of environments, for the limit tensors' first dimension.
        device: Device the limit tensors are created on.
        position_limits: Lower and upper bound of the tendon command [m or rad].

    Returns:
        The tendon indices as a device tensor, so per-step commands do not upload them, and the
        lower / upper limit tensors, shaped ``(num_envs, n_tendons)``.

    Raises:
        ValueError: If a requested tendon is not present on the articulation.
    """
    indices, _ = hand.find_fixed_tendons(tendon_names, preserve_order=True)
    if len(indices) != len(tendon_names):
        raise ValueError(f"Expected {len(tendon_names)} actuated tendons, found {len(indices)}.")
    shape = (num_envs, len(indices))
    lower, upper = position_limits
    return (
        torch.tensor(indices, dtype=torch.long, device=device),
        torch.full(shape, lower, device=device),
        torch.full(shape, upper, device=device),
    )
