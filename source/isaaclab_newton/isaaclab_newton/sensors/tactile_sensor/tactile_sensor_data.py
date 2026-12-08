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

    _deformation: wp.array | None = None
    _status: wp.array | None = None
    _valid: wp.array | None = None
    _deformation_map: wp.array | None = None
    _valid_map: wp.array | None = None

    _deformation_ta: ProxyArray | None = None
    _status_ta: ProxyArray | None = None
    _valid_ta: ProxyArray | None = None
    _deformation_map_ta: ProxyArray | None = None
    _valid_map_ta: ProxyArray | None = None

    @property
    def deformation(self) -> ProxyArray:
        """Normal skin deformation [m] at each taxel.

        Shape is ``(N, S, T)``, dtype ``wp.float32``, where ``N`` is the number of environments,
        ``S`` is the number of sensing shapes per environment, and ``T`` is the number of taxels.
        """
        return self._deformation_ta

    @property
    def status(self) -> ProxyArray:
        """Per-taxel :class:`newton.sensors.SensorTactile.Status` bitflags.

        Shape is ``(N, S, T)``, dtype ``wp.int32``.
        """
        return self._status_ta

    @property
    def valid(self) -> ProxyArray:
        """Boolean validity mask per taxel derived from :attr:`status`.

        Shape is ``(N, S, T)``, dtype ``wp.bool``. True when none of the configured invalid status
        flags are set.
        """
        return self._valid_ta

    @property
    def deformation_map(self) -> ProxyArray | None:
        """2D normal deformation map [m], optionally max-pooled over valid taxels.

        Shape is ``(N, S, H_out, W_out)``, dtype ``wp.float32``, or ``None`` when
        :attr:`TactileSensorCfg.grid_shape` is not configured. Off-skin and invalid pixels are 0.
        """
        return self._deformation_map_ta

    @property
    def valid_map(self) -> ProxyArray | None:
        """Boolean validity mask for :attr:`deformation_map`.

        Shape is ``(N, S, H_out, W_out)``, dtype ``wp.bool``, or ``None`` when
        :attr:`TactileSensorCfg.grid_shape` is not configured. True when at least one valid
        on-skin taxel falls in the output pixel's pooling window.
        """
        return self._valid_map_ta

    def create_buffers(
        self,
        num_envs: int,
        num_sensors: int,
        num_taxels: int,
        device: str,
        *,
        map_shape: tuple[int, int] | None = None,
    ) -> None:
        """Allocate device buffers and their :class:`ProxyArray` views."""
        self._deformation = wp.zeros((num_envs, num_sensors, num_taxels), dtype=wp.float32, device=device)
        self._status = wp.zeros((num_envs, num_sensors, num_taxels), dtype=wp.int32, device=device)
        self._valid = wp.ones((num_envs, num_sensors, num_taxels), dtype=wp.bool, device=device)
        self._deformation_ta = ProxyArray(self._deformation)
        self._status_ta = ProxyArray(self._status)
        self._valid_ta = ProxyArray(self._valid)

        if map_shape is not None:
            map_h, map_w = map_shape
            self._deformation_map = wp.zeros((num_envs, num_sensors, map_h, map_w), dtype=wp.float32, device=device)
            self._valid_map = wp.zeros((num_envs, num_sensors, map_h, map_w), dtype=wp.bool, device=device)
            self._deformation_map_ta = ProxyArray(self._deformation_map)
            self._valid_map_ta = ProxyArray(self._valid_map)
        else:
            self._deformation_map = None
            self._valid_map = None
            self._deformation_map_ta = None
            self._valid_map_ta = None
