# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Data container for the Newton hydroelastic tactile sensor."""

from __future__ import annotations

import warp as wp

from isaaclab.utils.warp import ProxyArray


class TactileSensorData:
    """Data container for :class:`~isaaclab_newton.sensors.TactileSensor`."""

    _deformation: ProxyArray | None = None
    _status: ProxyArray | None = None
    _valid: ProxyArray | None = None
    _deformation_map: ProxyArray | None = None
    _valid_map: ProxyArray | None = None

    @property
    def deformation(self) -> ProxyArray | None:
        """Normal surface deformation [m] at each taxel.

        Shape is ``(N, S, T)``, dtype ``wp.float32``, where ``N`` is the number of environments,
        ``S`` is the number of sensing shapes per environment, and ``T`` is the number of taxels.
        ``None`` before initialization or after invalidation.
        """
        return self._deformation

    @property
    def status(self) -> ProxyArray | None:
        """Per-taxel :class:`newton.sensors.SensorTactile.Status` bitflags.

        Shape is ``(N, S, T)``, dtype ``wp.int32``, or ``None`` before initialization or after invalidation.
        """
        return self._status

    @property
    def valid(self) -> ProxyArray | None:
        """Boolean validity mask per taxel derived from :attr:`status`.

        Shape is ``(N, S, T)``, dtype ``wp.bool``, or ``None`` before initialization or after invalidation.
        True when none of the configured invalid status flags are set.
        """
        return self._valid

    @property
    def deformation_map(self) -> ProxyArray | None:
        """2D normal deformation map [m], optionally max-pooled over valid taxels.

        Shape is ``(N, S, H_out, W_out)``, dtype ``wp.float32``, or ``None`` when
        :attr:`TactileSensorCfg.grid_shape` is not configured. Off-pad and invalid pixels are 0.
        """
        return self._deformation_map

    @property
    def valid_map(self) -> ProxyArray | None:
        """Boolean validity mask for :attr:`deformation_map`.

        Shape is ``(N, S, H_out, W_out)``, dtype ``wp.bool``, or ``None`` when
        :attr:`TactileSensorCfg.grid_shape` is not configured. True when at least one valid
        on-pad taxel falls in the output pixel's pooling window.
        """
        return self._valid_map

    def create_buffers(
        self,
        num_envs: int,
        num_sensors: int,
        num_taxels: int,
        device: str,
        *,
        map_shape: tuple[int, int] | None = None,
    ) -> None:
        """Allocate device buffers as :class:`ProxyArray` views."""
        self._deformation = ProxyArray(wp.zeros((num_envs, num_sensors, num_taxels), dtype=wp.float32, device=device))
        self._status = ProxyArray(wp.zeros((num_envs, num_sensors, num_taxels), dtype=wp.int32, device=device))
        self._valid = ProxyArray(wp.ones((num_envs, num_sensors, num_taxels), dtype=wp.bool, device=device))

        if map_shape is not None:
            map_h, map_w = map_shape
            self._deformation_map = ProxyArray(
                wp.zeros((num_envs, num_sensors, map_h, map_w), dtype=wp.float32, device=device)
            )
            self._valid_map = ProxyArray(wp.zeros((num_envs, num_sensors, map_h, map_w), dtype=wp.bool, device=device))
        else:
            self._deformation_map = None
            self._valid_map = None

    def clear(self) -> None:
        """Release all owned buffer handles."""
        self._deformation = None
        self._status = None
        self._valid = None
        self._deformation_map = None
        self._valid_map = None
