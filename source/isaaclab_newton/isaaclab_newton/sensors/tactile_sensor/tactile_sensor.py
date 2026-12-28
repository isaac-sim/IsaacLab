# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton hydroelastic tactile sensor wrapper for Isaac Lab."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import warp as wp
from newton.sensors import SensorTactile as NewtonTactileSensor

import isaaclab.utils.string as string_utils
from isaaclab.cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE, expand_env_regex_ns
from isaaclab.sensors.sensor_base import SensorBase

from .tactile_sensor_data import TactileSensorData

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext

    from .tactile_sensor_cfg import TactileSensorCfg

logger = logging.getLogger(__name__)


@wp.kernel(enable_backward=False)
def _copy_from_newton_kernel(
    env_mask: wp.array(dtype=wp.bool),
    num_sensors: int,
    invalid_status_mask: int,
    newton_deformation: wp.array2d(dtype=wp.float32),
    newton_status: wp.array2d(dtype=wp.int32),
    deformation: wp.array3d(dtype=wp.float32),
    status: wp.array3d(dtype=wp.int32),
    valid: wp.array3d(dtype=wp.bool),
) -> None:
    """Copy deformation and status from Newton's flat sensor view into ``(N, S, T)`` buffers."""
    env, sensor, taxel = wp.tid()
    if not env_mask[env]:
        return

    src_idx = env * num_sensors + sensor
    s = newton_status[src_idx, taxel]
    deformation[env, sensor, taxel] = newton_deformation[src_idx, taxel]
    status[env, sensor, taxel] = s
    valid[env, sensor, taxel] = (s & invalid_status_mask) == 0


@cache
def _make_pool_deformation_map_kernel(pool_size: int) -> wp.Kernel:
    """Build a 2D max-pooling kernel specialized for a constant ``pool_size``."""

    @wp.kernel(enable_backward=False, module="unique")
    def _pool_deformation_map_kernel(
        env_mask: wp.array(dtype=wp.bool),
        grid_to_taxel: wp.array2d(dtype=wp.int32),
        deformation: wp.array3d(dtype=wp.float32),
        valid: wp.array3d(dtype=wp.bool),
        deformation_map: wp.array4d(dtype=wp.float32),
        valid_map: wp.array4d(dtype=wp.bool),
    ) -> None:
        """Project valid taxel deformations onto a 2D grid with deterministic max pooling."""
        env, sensor, r_out, c_out = wp.tid()
        if not env_mask[env]:
            return

        r_base = r_out * wp.static(pool_size)
        c_base = c_out * wp.static(pool_size)
        max_val = float(0.0)
        any_valid = int(0)
        for dr in range(wp.static(pool_size)):
            for dc in range(wp.static(pool_size)):
                taxel = grid_to_taxel[r_base + dr, c_base + dc]
                if taxel >= 0:
                    if valid[env, sensor, taxel]:
                        any_valid = 1
                        val = deformation[env, sensor, taxel]
                        if val > max_val:
                            max_val = val

        deformation_map[env, sensor, r_out, c_out] = max_val
        valid_map[env, sensor, r_out, c_out] = any_valid != 0

    return _pool_deformation_map_kernel


@wp.kernel(enable_backward=False)
def _reset_tactile_sensor_kernel(
    env_mask: wp.array(dtype=wp.bool),
    deformation: wp.array3d(dtype=wp.float32),
    status: wp.array3d(dtype=wp.int32),
    valid: wp.array3d(dtype=wp.bool),
) -> None:
    """Clear per-taxel deformation and status buffers for masked environments."""
    env, sensor, taxel = wp.tid()
    if not env_mask[env]:
        return

    deformation[env, sensor, taxel] = 0.0
    status[env, sensor, taxel] = 0
    valid[env, sensor, taxel] = True


@wp.kernel(enable_backward=False)
def _reset_tactile_map_kernel(
    env_mask: wp.array(dtype=wp.bool),
    static_valid_map: wp.array2d(dtype=wp.bool),
    deformation_map: wp.array4d(dtype=wp.float32),
    valid_map: wp.array4d(dtype=wp.bool),
) -> None:
    """Clear 2D tactile map buffers for masked environments."""
    env, sensor, r_out, c_out = wp.tid()
    if not env_mask[env]:
        return

    deformation_map[env, sensor, r_out, c_out] = 0.0
    valid_map[env, sensor, r_out, c_out] = static_valid_map[r_out, c_out]


class TactileSensor(SensorBase):
    """Hydroelastic tactile sensor wrapping :class:`newton.sensors.SensorTactile`.

    Measures normal surface deformation [m] at a configured set of taxels on compliant hydroelastic
    shapes. Both sensing shapes and readable counterpart shapes must have SDFs, hydroelastic
    contact enabled, and zero contact margin, and the active Newton solver must use Newton's
    collision pipeline.

    Example::

        sim_cfg = SimulationCfg(
            physics=NewtonCfg(
                solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False),
                collision_cfg=NewtonCollisionPipelineCfg(
                    sdf_hydroelastic_config=HydroelasticSDFCfg(),
                ),
            ),
        )
        tactile_cfg = TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/elastomer/pad",
            taxel_points=points,  # (T, 3) local frame [m]
            taxel_normals=normals,  # (T, 3) outward unit normals
        )
        # Readings evaluate lazily on access:
        # deform = scene["tactile"].data.deformation.torch  # (N, S, T)
    """

    cfg: TactileSensorCfg
    """The configuration parameters."""

    __backend_name__: ClassVar[str] = "newton"

    def __init__(self, cfg: TactileSensorCfg, sim: SimulationContext) -> None:
        """Initialize the tactile sensor.

        Args:
            cfg: Configuration parameters for the tactile sensor.
            sim: The simulation the sensor belongs to.
        """
        super().__init__(cfg, sim)

        self._data: TactileSensorData = TactileSensorData()
        self._tactile_view: NewtonTactileSensor | None = None
        self._num_sensors: int = 0
        self._num_taxels: int = 0
        self._sensor_names: list[str] = []
        self._counterpart_names: list[str] = []
        self._grid_to_taxel: wp.array | None = None
        self._static_valid_map: wp.array | None = None
        self._map_shape: tuple[int, int] | None = None
        self._pool_kernel: wp.Kernel | None = None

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
        return list(self._sensor_names)

    @property
    def counterpart_names(self) -> list[str]:
        """Ordered leaf names of readable counterpart shapes for the first sensing shape."""
        return list(self._counterpart_names)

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
        return string_utils.resolve_matching_names(name_keys, self._sensor_names, preserve_order)

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Reset sensor timers and clear deformation/status buffers for the selected environments."""
        if self._data._deformation is None:
            return
        env_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(None, env_mask)

        wp.launch(
            _reset_tactile_sensor_kernel,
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
                _reset_tactile_map_kernel,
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

    def _initialize_impl(self) -> None:
        """PHYSICS_READY callback: schedule Newton ``SensorTactile`` binding once the collision pipeline exists."""
        super()._initialize_impl()

        if self._backend_manager.backend.solver is not None:
            self._bind_solver()
        else:
            self._backend_manager.register_solver_init_callback(self._bind_solver, owner=self)

    def _bind_solver(self) -> None:
        """Construct the Newton tactile sensor once ``init_solver`` has built the collision pipeline."""
        backend = self._backend_manager.backend
        if backend.collision_pipeline is None:
            raise NotImplementedError(
                "Newton tactile sensors require Newton's collision pipeline with hydroelastic contact "
                "(for example, MJWarpSolverCfg(use_mujoco_contacts=False))."
            )
        clone_plan = self._sim.get_clone_plan()
        env_template = clone_plan.env_template if clone_plan is not None else DEFAULT_ENV_TEMPLATE

        sensing = expand_env_regex_ns(self.cfg.prim_path, env_template)
        counterparts = "|".join(expand_env_regex_ns(expr, env_template) for expr in self.cfg.filter_shape_prim_expr)
        view = NewtonTactileSensor(
            backend.model,
            backend.collision_pipeline,
            re.compile(sensing),
            np.asarray(self.cfg.taxel_points, dtype=np.float32),
            np.asarray(self.cfg.taxel_normals, dtype=np.float32),
            counterpart_shapes=re.compile(counterparts) if counterparts else None,
            max_depth=self.cfg.max_depth,
            tolerance=self.cfg.tolerance,
            reference_search=self.cfg.reference_search,
            verbose=self.cfg.verbose,
        )
        self._create_buffers(view)
        self._tactile_view = view

    def _create_buffers(self, view: NewtonTactileSensor) -> None:
        if view.sensor_count == 0:
            raise RuntimeError("Tactile sensor matched zero sensing shapes. Check 'prim_path'.")

        num_sensors = view.sensor_count // self._num_envs
        model = self._backend_manager.backend.model
        sensing_worlds = np.asarray(model.shape_world.numpy(), dtype=np.int32)[view.sensing_indices]
        expected_worlds = np.repeat(np.arange(self._num_envs, dtype=np.int32), num_sensors)
        if not np.array_equal(sensing_worlds, expected_worlds):
            raise RuntimeError(
                "Tactile sensing shapes must cover every environment equally in world order "
                f"(expected equal counts across worlds 0..{self._num_envs - 1}; "
                f"got worlds {sensing_worlds.tolist()})."
            )

        self._num_sensors = num_sensors
        self._num_taxels = view.taxel_count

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
            self._pool_kernel = _make_pool_deformation_map_kernel(pool)
        else:
            self._map_shape = None
            self._grid_to_taxel = None
            self._static_valid_map = None
            self._pool_kernel = None

        self._data.create_buffers(
            self._num_envs,
            self._num_sensors,
            self._num_taxels,
            self._device,
            map_shape=self._map_shape,
        )
        if self._map_shape is not None:
            wp.launch(
                _reset_tactile_map_kernel,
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

    def _update_buffers_impl(self, env_mask: wp.array) -> None:
        """Copy tactile readings from Newton and update optional 2D pooled maps."""
        self.tactile_view.update(self._backend_manager.backend.state_0)

        wp.launch(
            _copy_from_newton_kernel,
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
                self._pool_kernel,
                dim=(self._num_envs, self._num_sensors, *self._map_shape),
                inputs=[
                    env_mask,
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

    def _invalidate_initialize_callback(self, event) -> None:
        """Release the Newton sensor when its owning backend closes."""
        super()._invalidate_initialize_callback(event)
        self._tactile_view = None
        self._grid_to_taxel = None
        self._static_valid_map = None
        self._map_shape = None
        self._num_sensors = 0
        self._num_taxels = 0
        self._sensor_names = []
        self._counterpart_names = []
        self._data.clear()
