# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Newton hydroelastic tactile sensor."""

from __future__ import annotations

import re
from dataclasses import MISSING
from typing import TYPE_CHECKING, Any

import numpy as np

from isaaclab.cloner import expand_env_regex_ns
from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .tactile_sensor import TactileSensor


@configclass
class TactileSensorCfg(SensorBaseCfg):
    """Configuration for the Newton hydroelastic tactile sensor.

    Wraps :class:`newton.sensors.SensorTactile`, which reports normal skin deformation [m] at a
    set of taxels on compliant hydroelastic shapes, and adds Isaac Lab shape-regex selection,
    status-derived validity masks, and optional 2D max-pooled deformation maps. Sensing and
    counterpart shapes must have texture SDFs, hydroelastic contact enabled, and zero contact
    margin.
    """

    class_type: type[TactileSensor] | str = "{DIR}.tactile_sensor:TactileSensor"

    sensor_shape_prim_expr: list[str] = []
    """Optional list of shape prim path expressions selecting sensing shapes.

    When empty, :attr:`SensorBaseCfg.prim_path` is matched against Newton shape labels instead.
    Expressions are whole-path Python regular expressions and may contain ``{ENV_REGEX_NS}``.
    """

    filter_shape_prim_expr: list[str] = []
    """Optional list of shape prim path expressions restricting readable counterpart shapes.

    When empty, every hydroelastic shape paired with a sensing shape in Newton's collision pipeline
    is read. Expressions are whole-path Python regular expressions and may contain ``{ENV_REGEX_NS}``.
    """

    taxel_points: Any = MISSING
    """Taxel positions in the sensing shape's local frame [m], shape ``(taxel_count, 3)``."""

    taxel_normals: Any = MISSING
    """Outward taxel normals in the sensing shape's local frame, shape ``(taxel_count, 3)``."""

    max_depth: float | None = None
    """Maximum inward search distance [m]. Defaults to Newton's sensor SDF domain diagonal."""

    tolerance: float = 1.0e-5
    """Accuracy of resolved deformation readings [m]. Defaults to ``1e-5``."""

    reference_search: float = 5.0e-3
    """Distance [m] searched along each taxel normal for the undeformed surface. Defaults to ``5e-3``."""

    accept_geometric_miss: bool = True
    """Whether :attr:`newton.sensors.SensorTactile.Status.GEOMETRIC_MISS` is treated as valid in
    :attr:`TactileSensorData.valid` and :attr:`TactileSensorData.deformation_map`.

    When True, only ``NO_REFERENCE | UNRESOLVED | DEPTH_LIMIT`` mark a reading invalid.
    When False, ``GEOMETRIC_MISS`` (which is a lower bound rather than a resolved root) is also
    marked invalid. Defaults to True.
    """

    grid_shape: tuple[int, int] | None = None
    """Optional ``(height, width)`` 2D grid shape for projecting taxels into an image map.

    When set, :attr:`grid_mask` must also be provided, and :attr:`TactileSensorData.deformation_map`
    and :attr:`TactileSensorData.valid_map` are populated on every update.
    """

    grid_mask: Any = None
    """Optional boolean mask of shape :attr:`grid_shape` selecting which grid pixels are taxels.

    ``int(np.count_nonzero(grid_mask))`` must equal ``len(taxel_points)``; taxels map to True pixels
    in row-major order.
    """

    pool_size: int = 1
    """Square max-pooling factor applied to :attr:`grid_shape` when building
    :attr:`TactileSensorData.deformation_map`.

    Must be a positive integer dividing both ``grid_shape[0]`` and ``grid_shape[1]``. Defaults to 1.
    """

    verbose: bool | None = None
    """Whether to log Newton ``SensorTactile`` initialization details. Defaults to None."""

    def validate_config(self) -> None:
        """Validate shape regexes, taxel arrays, and optional 2D grid/pooling parameters."""
        for field_name, exprs in (
            ("sensor_shape_prim_expr", self.sensor_shape_prim_expr),
            ("filter_shape_prim_expr", self.filter_shape_prim_expr),
        ):
            for expr in exprs:
                expanded = expand_env_regex_ns(expr)
                if not expanded.startswith("/"):
                    raise ValueError(f"{field_name} must contain absolute path regexes: {expr!r}.")
                re.compile(expanded)

        points = np.asarray(self.taxel_points, dtype=np.float32)
        normals = np.asarray(self.taxel_normals, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(f"taxel_points must have shape (taxel_count, 3) with taxel_count > 0; got {points.shape}.")
        if normals.shape != points.shape:
            raise ValueError(f"taxel_normals must match taxel_points shape {points.shape}; got {normals.shape}.")

        if self.pool_size < 1:
            raise ValueError(f"pool_size must be >= 1; got {self.pool_size}.")

        if (self.grid_shape is None) != (self.grid_mask is None):
            raise ValueError("grid_shape and grid_mask must either both be set or both be None.")

        if self.grid_shape is not None:
            if len(self.grid_shape) != 2 or self.grid_shape[0] <= 0 or self.grid_shape[1] <= 0:
                raise ValueError(f"grid_shape must be a pair of positive integers; got {self.grid_shape!r}.")
            height, width = self.grid_shape
            if height % self.pool_size != 0 or width % self.pool_size != 0:
                raise ValueError(f"pool_size={self.pool_size} must divide grid_shape={self.grid_shape} evenly.")
            mask = np.asarray(self.grid_mask, dtype=bool)
            if mask.shape != (height, width):
                raise ValueError(f"grid_mask must have shape {self.grid_shape}; got {mask.shape}.")
            active_taxels = int(np.count_nonzero(mask))
            if active_taxels != len(points):
                raise ValueError(
                    f"grid_mask has {active_taxels} True entries, which must equal taxel_count={len(points)}."
                )
