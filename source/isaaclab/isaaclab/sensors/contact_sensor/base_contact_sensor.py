# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import logging
import re
import warnings
from abc import abstractmethod
from collections.abc import Sequence
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

import warp as wp

from pxr import Usd, UsdPhysics

from ... import cloner
from ... import sim as sim_utils
from ...cloner.cloner_cfg import DEFAULT_ENV_TEMPLATE
from ...utils import string as string_utils
from ...utils.warp import ProxyArray
from ..sensor_base import SensorBase
from .base_contact_sensor_data import BaseContactSensorData

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext

    from .contact_sensor_cfg import ContactSensorCfg

logger = logging.getLogger(__name__)


class BaseContactSensor(SensorBase):
    """A contact reporting sensor.

    The contact sensor reports the normal contact forces on a rigid body in the world frame.
    It relies on the physics engine's contact reporting API to be activated on the rigid bodies.

    To enable the contact reporter on a rigid body, please make sure to enable the
    :attr:`isaaclab.sim.spawners.RigidObjectSpawnerCfg.activate_contact_sensors` on your
    asset spawner configuration. This will enable the contact reporter on all the rigid bodies
    in the asset.

    The sensor can be configured to report the contact forces on a set of bodies with a given
    filter pattern using the :attr:`ContactSensorCfg.filter_prim_paths_expr`. This is useful
    when you want to report the contact forces between the sensor bodies and a specific set of
    bodies in the scene. The data can be accessed using the :attr:`ContactSensorData.normal_force_matrix_w`.

    The force matrix reports each sensor body against each resolved filter body.
    """

    cfg: ContactSensorCfg
    """The configuration parameters."""

    __backend_name__: str = "base"
    """The name of the backend for the contact sensor."""

    def __init__(self, cfg: ContactSensorCfg, sim: SimulationContext):
        """Initializes the contact sensor object.

        Args:
            cfg: The configuration parameters.
            sim: The simulation the sensor belongs to.
        """
        super().__init__(cfg, sim)
        if cfg.history_length < 0:
            raise ValueError(f"History length must be greater than 0! Received: {cfg.history_length}")

    def update(self, dt: float, force_recompute: bool = False) -> None:
        """Advance the sensor timestamp and update history-bearing buffers.

        Args:
            dt: Time elapsed since the previous sensor update [s].
            force_recompute: Whether to recompute the sensor buffers regardless of their
                configured update period. Defaults to False.
        """
        super().update(dt, force_recompute=force_recompute)
        if self._is_initialized and self.cfg.history_length > 0:
            self._update_outdated_buffers()

    def __str__(self) -> str:
        """Returns: A string containing information about the instance."""
        return (
            f"Contact sensor @ '{self.cfg.prim_path}': \n"
            f"\tupdate period (s) : {self.cfg.update_period}\n"
            f"\tnumber of sensors : {self.num_sensors}\n"
            f"\tbody names        : {self.body_names}\n"
        )

    """
    Properties
    """

    @property
    @abstractmethod
    def num_instances(self) -> int | None:
        """Number of instances of the sensor."""
        raise NotImplementedError(f"Num instances is not implemented for {self.__class__.__name__}.")

    @property
    @abstractmethod
    def data(self) -> BaseContactSensorData:
        """Data from the sensor."""
        raise NotImplementedError(f"Data is not implemented for {self.__class__.__name__}.")

    @property
    @abstractmethod
    def num_sensors(self) -> int:
        """Number of sensors per environment."""
        raise NotImplementedError(f"Num sensors is not implemented for {self.__class__.__name__}.")

    @property
    @abstractmethod
    def body_names(self) -> list[str] | None:
        """Ordered names of shapes or bodies with contact sensors attached."""
        raise NotImplementedError(f"Body names is not implemented for {self.__class__.__name__}.")

    @property
    @abstractmethod
    def contact_view(self) -> None:
        """View for the contact forces captured.

        .. note::
            None if there is no view associated with the sensor.
        """
        raise NotImplementedError(f"Contact view is not implemented for {self.__class__.__name__}.")

    """
    Operations
    """

    @abstractmethod
    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array(dtype=wp.bool) | None = None):
        """Resets the sensor.

        Args:
            env_ids: The indices of the environments to reset. Defaults to None: all the environments are reset.
            env_mask: The masks of the environments to reset. Defaults to None: all the environments are reset.
        """
        # reset the timers and counters
        super().reset(env_ids, env_mask)

    def find_sensors(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Find sensors in the contact sensor based on the name keys.

        Args:
            name_keys: A regular expression or a list of regular expressions to match the body names.
            preserve_order: Whether to preserve the order of the name keys in the output. Defaults to False.

        Returns:
            A tuple of lists containing the sensor indices and names.
        """
        return string_utils.resolve_matching_names(name_keys, self.body_names, preserve_order)

    def _resolve_first_transition_tolerance(self, abs_tol: float | None) -> float:
        """Resolves the tolerance used to detect a first contact or first air transition.

        Valid air and contact timers are integer multiples of the sensor update interval, so half an
        interval is the midpoint between "one update ago" and "two updates ago". Using it as the
        tolerance keeps the comparison robust to the float32 rounding of the timers, which exceeds
        any small fixed tolerance for periods of a few tenths of a second.

        Args:
            abs_tol: The caller-provided tolerance [s]. If None, half the sensor update interval
                is used.

        Returns:
            The absolute tolerance to add to the queried time period [s].
        """
        if abs_tol is not None:
            return abs_tol
        # An update period of 0.0 means the sensor is updated on every physics step.
        return 0.5 * max(self.cfg.update_period, self._sim_physics_dt)

    def _resolve_prim_paths(self, *, stage_order: bool = False) -> tuple[list[str], list[str], list[list[str]]]:
        """Resolve USD sensor bodies and explicit filter regexes before native view creation.

        Sensor discovery retains its leaf-name convention. Filters full-match body paths: an
        Xform or a collider inside a rigid body is not a body. Each filter body gets one column.
        Planned instances are expanded once, in numeric or native PhysX stage order.
        """
        *parents, leaf = sim_utils.split_path_expr(self.cfg.prim_path)
        name = re.compile(leaf)
        bodies = sim_utils.resolve_matching_prims_from_source(
            "/".join(parents),
            lambda prim: bool(name.fullmatch(prim.GetName()))
            and "PhysxContactReportAPI" in prim.GetPrimTypeInfo().GetAppliedAPISchemas(),
            raise_if_no_matches=False,
            traverse_instance_prims=False,
        )
        if not bodies:
            raise RuntimeError(
                f"Sensor at path '{self.cfg.prim_path}' could not find any bodies with contact reporter API."
                "\nHINT: Make sure to enable 'activate_contact_sensors' in the corresponding asset spawn configuration."
            )
        plan = self._sim.get_clone_plan()
        filters = {}
        for expr in self.cfg.filter_prim_paths_expr:
            expr = cloner.expand_env_regex_ns(expr)
            matches = (
                sim_utils.resolve_matching_prims_from_source(expr)
                if cloner.path.match(expr, plan.env_template if plan is not None else DEFAULT_ENV_TEMPLATE) is not None
                else [(prim, prim.GetPath().pathString) for prim in sim_utils.find_matching_prims(expr)]
            )
            partners = [
                dest
                for prim, dest in matches
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or (
                    prim.HasAPI(UsdPhysics.CollisionAPI)
                    and sim_utils.get_first_matching_ancestor_prim(
                        prim.GetPath(), lambda parent: parent.HasAPI(UsdPhysics.RigidBodyAPI), self.stage
                    )
                    is None
                )
            ]
            if not partners:
                raise ValueError(f"Contact filter '{expr}' matches no rigid bodies or static colliders.")
            filters.update(dict.fromkeys(sim_utils.path_expr_to_glob(dest) for dest in partners))
        filter_worlds = [None if plan is None else cloner.path.match(expr, plan.env_template) for expr in filters]
        stage_ranks = None
        if stage_order and plan is not None:
            stage_ranks = {}
            prims = iter(Usd.PrimRange(self.stage.GetPseudoRoot()))
            for prim in prims:
                root = prim.GetPath().pathString
                if (env := cloner.path.match(root, plan.env_template)) is not None:
                    stage_ranks[env.instance] = len(stage_ranks)
                    prims.PruneChildren()
        sensors, filter_rows = [], []
        for _, expr in bodies:
            paths = cloner.path.expand_env_pattern(sim_utils.path_expr_to_glob(expr), plan, world_order=stage_ranks)
            if filters:
                for sensor in paths:
                    env = None if plan is None else cloner.path.match(sensor, plan.env_template)
                    filter_rows.append(
                        [
                            plan.env_template.format(env.instance) + partner.suffix
                            if env is not None and partner is not None and fnmatchcase(env.instance, partner.instance)
                            else pattern
                            for pattern, partner in zip(filters, filter_worlds, strict=True)
                        ]
                    )
            sensors.extend(paths)
        return [prim.GetName() for prim, _ in bodies], sensors, filter_rows

    @abstractmethod
    def compute_first_contact(self, dt: float, abs_tol: float | None = None) -> ProxyArray:
        """Checks if bodies that have established contact within the last :attr:`dt` seconds.

        This function checks if the bodies have established contact within the last :attr:`dt` seconds
        by comparing the current contact time with the given time period. If the contact time is less
        than the given time period, then the bodies are considered to be in contact. Outdated sensor
        buffers are refreshed before the comparison.

        .. note::
            The function assumes that :attr:`dt` is a factor of the sensor update time-step. In other
            words :math:`dt / dt_sensor = n`, where :math:`n` is a natural number. This is always true
            if the sensor is updated by the physics or the environment stepping time-step and the sensor
            is read by the environment stepping time-step.

        Args:
            dt: The time period since the contact was established.
            abs_tol: The absolute tolerance for the comparison [s]. Defaults to None, in which case
                half the sensor update interval is used.

        Returns:
            A boolean tensor indicating the bodies that have established contact within the last
            :attr:`dt` seconds. Shape is (N, B), where N is the number of sensors and B is the
            number of bodies in each sensor.

        Raises:
            RuntimeError: If the sensor is not configured to track contact time.
        """
        raise NotImplementedError(f"Compute first contact is not implemented for {self.__class__.__name__}.")

    @abstractmethod
    def compute_first_air(self, dt: float, abs_tol: float | None = None) -> ProxyArray:
        """Checks if bodies that have broken contact within the last :attr:`dt` seconds.

        This function checks if the bodies have broken contact within the last :attr:`dt` seconds
        by comparing the current air time with the given time period. If the air time is less
        than the given time period, then the bodies are considered to not be in contact. Outdated sensor
        buffers are refreshed before the comparison.

        .. note::
            It assumes that :attr:`dt` is a factor of the sensor update time-step. In other words,
            :math:`dt / dt_sensor = n`, where :math:`n` is a natural number. This is always true if
            the sensor is updated by the physics or the environment stepping time-step and the sensor
            is read by the environment stepping time-step.

        Args:
            dt: The time period since the contract is broken.
            abs_tol: The absolute tolerance for the comparison [s]. Defaults to None, in which case
                half the sensor update interval is used.

        Returns:
            A boolean tensor indicating the bodies that have broken contact within the last :attr:`dt` seconds.
            Shape is (N, B), where N is the number of sensors and B is the number of bodies in each sensor.

        Raises:
            RuntimeError: If the sensor is not configured to track contact time.
        """
        raise NotImplementedError(f"Compute first air is not implemented for {self.__class__.__name__}.")

    """
    Implementation.
    """

    @abstractmethod
    def _initialize_impl(self):
        super()._initialize_impl()
        self._warn_bodies_without_colliders()

    def _warn_bodies_without_colliders(self):
        """Warn about sensor bodies without an enabled collider: they can never report a contact."""
        if self.cfg.sensor_shape_prim_expr:
            return
        *parents, leaf = sim_utils.split_path_expr(self.cfg.prim_path)
        try:
            name = re.compile(leaf)
        except re.error:
            return  # (a group spanning path segments has no leaf-name expression to check)
        bodies = sim_utils.resolve_matching_prims_from_source(
            "/".join(parents),
            lambda prim: bool(name.fullmatch(prim.GetName())) and prim.HasAPI(UsdPhysics.RigidBodyAPI),
            raise_if_no_matches=False,
        )
        missing = [prim.GetName() for prim, _ in bodies if not _has_enabled_collider(prim)]
        if missing:
            logger.warning(
                f"Contact sensor at '{self.cfg.prim_path}' senses {len(missing)} of {len(bodies)} bodies without an"
                f" enabled collider, which always report zero contact: {missing}. Restrict 'prim_path' to the"
                " bodies with colliders to skip their per-step updates."
            )

    @abstractmethod
    def _create_buffers(self):
        """Creates the buffers for the sensor data."""
        raise NotImplementedError(f"Create buffers is not implemented for {self.__class__.__name__}.")

    @abstractmethod
    def _update_buffers_impl(self, env_mask: wp.array | None):
        """Fills the buffers of the sensor data.

        Args:
            env_mask: Mask of the environments to update. None: update all environments.
        """
        raise NotImplementedError(f"Update buffers is not implemented for {self.__class__.__name__}.")

    @property
    def num_bodies(self) -> int:
        """Deprecated property. Please use `num_sensors` instead."""
        warnings.warn(
            "The `num_bodies` property will be deprecated in a future release. Please use `num_sensors` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.num_sensors

    def find_bodies(self, name_keys: str | Sequence[str], preserve_order: bool = False) -> tuple[list[int], list[str]]:
        """Deprecated method. Please use `find_sensors` instead."""
        warnings.warn(
            "The `find_bodies` method will be deprecated in a future release. Please use `find_sensors` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.find_sensors(name_keys, preserve_order)


def _has_enabled_collider(body: Usd.Prim) -> bool:
    """Whether a rigid body owns an enabled collider, excluding the colliders of nested rigid bodies."""
    prims = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
    for prim in prims:
        if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prims.PruneChildren()
        elif prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetAttribute("physics:collisionEnabled").Get() is not False:
            return True
    return False
