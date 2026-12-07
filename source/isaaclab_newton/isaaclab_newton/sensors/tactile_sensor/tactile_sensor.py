# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton hydroelastic tactile sensor wrapper for Isaac Lab."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from newton.sensors import SensorTactile as NewtonTactileSensor

import isaaclab.utils.string as string_utils
from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE, expand_env_regex_ns
from isaaclab.sensors.sensor_base import SensorBase

from .tactile_sensor_data import TactileSensorData
from .tactile_sensor_kernels import (
    copy_from_newton_kernel,
    pool_deformation_map_kernel,
    reset_tactile_map_kernel,
    reset_tactile_sensor_kernel,
)

if TYPE_CHECKING:
    from .tactile_sensor_cfg import TactileSensorCfg

logger = logging.getLogger(__name__)


class TactileSensor(SensorBase):
    """Hydroelastic tactile sensor wrapping :class:`newton.sensors.SensorTactile`.

    Measures normal skin deformation [m] at a configured set of taxels on compliant hydroelastic
    shapes. Both sensing shapes and readable counterpart shapes must have texture SDFs, hydroelastic
    contact enabled, and zero contact margin, and the active Newton solver must use Newton's
    collision pipeline.
    """

    cfg: TactileSensorCfg
    """The configuration parameters."""

    __backend_name__: str = "newton"

    def __init__(self, cfg: TactileSensorCfg):
        """Initialize the tactile sensor.

        Args:
            cfg: Configuration parameters for the tactile sensor.
        """
        super().__init__(cfg)

        self._data: TactileSensorData = TactileSensorData()
        self._tactile_view: NewtonTactileSensor | None = None
        self._num_sensors: int = 0
        self._num_taxels: int = 0
        self._sensor_names: list[str] = []
        self._counterpart_names: list[str] = []
        self._grid_to_taxel: wp.array | None = None
        self._static_valid_map: wp.array | None = None
        self._map_shape: tuple[int, int] | None = None
        self._init_error: str | None = None

        status = NewtonTactileSensor.Status
        invalid_flags = status.NO_REFERENCE | status.UNRESOLVED | status.DEPTH_LIMIT
        if not self.cfg.accept_geometric_miss:
            invalid_flags |= status.GEOMETRIC_MISS
        self._invalid_status_mask: int = int(invalid_flags)

    def __str__(self) -> str:
        """Return a summary string for the sensor."""
        return (
            f"Tactile sensor @ '{self.cfg.prim_path}': \n"
            f"\tupdate period (s) : {self.cfg.update_period}\n"
            f"\tnumber of sensors : {self.num_sensors}\n"
            f"\tnumber of taxels  : {self.num_taxels}\n"
            f"\tsensor names      : {self.sensor_names}\n"
        )

    """
    Properties
    """

    @property
    def num_instances(self) -> int:
        """Number of sensing shapes per environment."""
        return self._num_sensors

    @property
    def data(self) -> TactileSensorData:
        """Tactile sensor data, refreshing outdated buffers lazily."""
        self._update_outdated_buffers()
        return self._data

    @property
    def num_sensors(self) -> int:
        """Number of sensing shapes per environment."""
        return self._num_sensors

    @property
    def num_taxels(self) -> int:
        """Number of taxels on each sensing shape."""
        return self._num_taxels

    @property
    def sensor_names(self) -> list[str]:
        """Ordered leaf names of the sensing shapes in one environment."""
        return self._sensor_names

    @property
    def counterpart_names(self) -> list[str]:
        """Ordered leaf names of readable counterpart shapes for the first sensing shape."""
        return self._counterpart_names

    @property
    def tactile_view(self) -> NewtonTactileSensor:
        """Underlying Newton :class:`~newton.sensors.SensorTactile` instance."""
        if self._tactile_view is None:
            raise RuntimeError("TactileSensor is not initialized.")
        return self._tactile_view

    """
    Operations
    """

    def find_sensors(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Find sensing shapes matching regular expression keys.

        Args:
            name_keys: A regular expression or sequence of regular expressions to match sensor names.
            preserve_order: Whether to preserve the order of ``name_keys`` in the returned lists.

        Returns:
            A tuple ``(indices, names)`` of matching sensing shapes.
        """
        if not self._sensor_names:
            if self._init_error is not None:
                raise ValueError(f"TactileSensor initialization failed: {self._init_error}")
            raise ValueError(
                "TactileSensor metadata is unavailable. Expected sensor names to be populated during"
                " PHYSICS_READY initialization."
            )
        return string_utils.resolve_matching_names(name_keys, self._sensor_names, preserve_order)

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        """Reset sensor timers and clear deformation/status buffers for the selected environments."""
        if self._data._deformation is None:
            return
        env_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(None, env_mask)

        wp.launch(
            reset_tactile_sensor_kernel,
            dim=(self._num_envs, self._num_sensors, self._num_taxels),
            inputs=[
                env_mask,
                self._data._deformation,
                self._data._status,
                self._data._valid,
            ],
            device=self._device,
        )
        if self._map_shape is not None:
            wp.launch(
                reset_tactile_map_kernel,
                dim=(self._num_envs, self._num_sensors, *self._map_shape),
                inputs=[
                    env_mask,
                    self._static_valid_map,
                    self._data._deformation_map,
                    self._data._valid_map,
                ],
                device=self._device,
            )

    """
    Implementation
    """

    def _initialize_impl(self):
        """PHYSICS_READY callback: schedule Newton ``SensorTactile`` binding once the collision pipeline exists."""
        super()._initialize_impl()

        if self._backend_manager.backend.solver is not None:
            self._bind_solver()
        else:
            self._backend_manager.register_solver_init_callback(self._bind_solver)

    def _bind_solver(self) -> None:
        """Bind the native Newton tactile sensor after ``init_solver`` constructs the collision pipeline."""
        clone_plan = self._sim.get_clone_plan()
        env_template = clone_plan.env_template if clone_plan is not None else DEFAULT_ENV_TEMPLATE

        shape_exprs = (
            [expand_env_regex_ns(expr, env_template) for expr in self.cfg.sensor_shape_prim_expr]
            if self.cfg.sensor_shape_prim_expr
            else expand_env_regex_ns(self.cfg.prim_path, env_template)
        )
        counterpart_exprs = (
            [expand_env_regex_ns(expr, env_template) for expr in self.cfg.filter_shape_prim_expr]
            if self.cfg.filter_shape_prim_expr
            else None
        )

        points = np.asarray(self.cfg.taxel_points, dtype=np.float32)
        normals = np.asarray(self.cfg.taxel_normals, dtype=np.float32)

        try:
            self._tactile_view = self._backend_manager.add_tactile_sensor(
                shape_names_expr=shape_exprs,
                taxel_points=points,
                taxel_normals=normals,
                counterpart_shape_expr=counterpart_exprs,
                max_depth=self.cfg.max_depth,
                tolerance=self.cfg.tolerance,
                reference_search=self.cfg.reference_search,
                verbose=self.cfg.verbose,
            )
            self._create_buffers()
            self._init_error = None
        except Exception as err:
            self._init_error = (
                f"failed to initialize tactile sensor for prim path '{self.cfg.prim_path}'"
                f" with sensor shape expr '{self.cfg.sensor_shape_prim_expr}': {err}"
            )
            raise RuntimeError(self._init_error) from err

    def _create_buffers(self) -> None:
        view = self.tactile_view
        total_sensor_count = view.sensor_count
        if total_sensor_count % self._num_envs != 0:
            raise RuntimeError(
                "Number of tactile sensing shapes is not an integer multiple of the number of environments. "
                f"Received {total_sensor_count} sensors across {self._num_envs} environments."
            )
        self._num_sensors = total_sensor_count // self._num_envs
        if self._num_sensors == 0:
            raise RuntimeError(
                "Tactile sensor matched zero sensing shapes. Check 'prim_path' or 'sensor_shape_prim_expr'."
            )
        self._num_taxels = view.taxel_count

        model = self._backend_manager.backend.model
        shape_labels = list(model.shape_label)
        self._sensor_names = [shape_labels[i].split("/")[-1] for i in view.sensing_indices[: self._num_sensors]]
        row0 = view.counterpart_indices[0] if view.counterpart_indices else []
        self._counterpart_names = [shape_labels[i].split("/")[-1] for i in row0]

        if self.cfg.grid_shape is not None:
            height, width = self.cfg.grid_shape
            pool = self.cfg.pool_size
            self._map_shape = (height // pool, width // pool)
            mask = np.asarray(self.cfg.grid_mask, dtype=bool)
            grid_to_taxel = np.full((height, width), -1, dtype=np.int32)
            grid_to_taxel[mask] = np.arange(self._num_taxels, dtype=np.int32)
            static_valid = mask.reshape(self._map_shape[0], pool, self._map_shape[1], pool).any(axis=(1, 3))
            self._grid_to_taxel = wp.array(grid_to_taxel, dtype=wp.int32, device=self._device)
            self._static_valid_map = wp.array(static_valid, dtype=wp.bool, device=self._device)
        else:
            self._map_shape = None
            self._grid_to_taxel = None
            self._static_valid_map = None

        self._data.create_buffers(
            self._num_envs,
            self._num_sensors,
            self._num_taxels,
            self._device,
            map_shape=self._map_shape,
        )
        if self._map_shape is not None:
            wp.launch(
                reset_tactile_map_kernel,
                dim=(self._num_envs, self._num_sensors, *self._map_shape),
                inputs=[
                    self._ALL_ENV_MASK,
                    self._static_valid_map,
                    self._data._deformation_map,
                    self._data._valid_map,
                ],
                device=self._device,
            )

        logger.info(
            f"Tactile sensor initialized: num_envs={self._num_envs}, num_sensors={self._num_sensors}, "
            f"num_taxels={self._num_taxels}, map_shape={self._map_shape}, device={self._device}"
        )

    def _update_buffers_impl(self, env_mask: wp.array):
        """Copy tactile readings from Newton and update optional 2D pooled maps."""
        backend = self._backend_manager.backend
        if backend.sensors_timestamp != backend.timestamp:
            # Supports kinematic-only workflows (e.g. write_root_pose + sim.forward without sim.step).
            self.tactile_view.update(backend.state_0)

        wp.launch(
            copy_from_newton_kernel,
            dim=(self._num_envs, self._num_sensors, self._num_taxels),
            inputs=[
                env_mask,
                self._num_sensors,
                self._invalid_status_mask,
                self.tactile_view.deformation,
                self.tactile_view.status,
            ],
            outputs=[
                self._data._deformation,
                self._data._status,
                self._data._valid,
            ],
            device=self._device,
        )
        if self._map_shape is not None:
            wp.launch(
                pool_deformation_map_kernel,
                dim=(self._num_envs, self._num_sensors, *self._map_shape),
                inputs=[
                    env_mask,
                    self.cfg.pool_size,
                    self._grid_to_taxel,
                    self._data._deformation,
                    self._data._valid,
                ],
                outputs=[
                    self._data._deformation_map,
                    self._data._valid_map,
                ],
                device=self._device,
            )

    """
    Internal simulation callbacks
    """

    def _invalidate_initialize_callback(self, event):
        """Release the Newton sensor when its owning backend closes."""
        super()._invalidate_initialize_callback(event)
        self._backend_manager.unregister_solver_init_callback(self._bind_solver)
        self._tactile_view = None
        self._grid_to_taxel = None
        self._static_valid_map = None
        self._map_shape = None
        self._num_sensors = 0
        self._num_taxels = 0
        self._sensor_names = []
        self._counterpart_names = []
        self._data._deformation = None
        self._data._status = None
        self._data._valid = None
        self._data._deformation_map = None
        self._data._valid_map = None
        self._data._deformation_ta = None
        self._data._status_ta = None
        self._data._valid_ta = None
        self._data._deformation_map_ta = None
        self._data._valid_map_ta = None
