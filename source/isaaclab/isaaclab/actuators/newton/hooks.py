# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lab lifecycle extensions for registered Newton actuator implementations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import warp as wp
    from newton.actuators import Actuator

    from ..actuator_base_cfg import ActuatorBaseCfg
    from ..actuator_collection import ActuatorCollection
    from .adapter import NewtonActuatorAdapter


@dataclass(frozen=True)
class NativeActuatorBinding:
    """A group's ownership within a possibly shared Newton actuator."""

    actuator: Actuator
    slots: tuple[int, ...]
    """Positions in the actuator's arrays belonging to this group, across all environments.

    Several groups or articulations can share an actuator. Modify only these slots unless
    deliberately configuring shared state; validate shared settings and initialize them idempotently.
    """


@dataclass
class NativeActuatorContext:
    """One runtime group's resources, valid for the lifetime of its articulation.

    Preparation provides parsed actuators before component-state allocation. Finalization adds
    the adapter. Solver initialization adds the Newton solver; host backends have no Newton
    model or solver. Resources are recreated when the simulation model is rebuilt.
    """

    cfg: ActuatorBaseCfg
    group_name: str
    articulation: Any
    collection: ActuatorCollection
    backend: str
    """``"newton"``, ``"physx"`` or ``"ov"``."""
    joint_names: tuple[str, ...]
    joint_indices: tuple[int, ...]
    """Joint indices in the articulation's public order."""
    bindings: tuple[NativeActuatorBinding, ...]
    control: Any
    """Newton Control or the host PhysxActuatorWrapper."""
    model: Any = None
    adapter: NewtonActuatorAdapter | None = None
    solver: Any = None


class NativeActuatorHooks:
    """Optional Lab-specific callbacks; register the class, not a shared instance.

    The class must accept no constructor arguments. Each articulation group gets its own instance.
    Use Newton component state/reset for ordinary drive state. These callbacks supplement that
    lifecycle; they never execute on each physics step. Do not retain resources across model rebuilds
    or install callbacks with lifetimes beyond the owning simulation backend.
    """

    def prepare(self, context: NativeActuatorContext) -> None:
        """Configure parsed actuators before their component states are allocated."""

    def finalize(self, context: NativeActuatorContext) -> None:
        """Bind Lab resources or sample startup parameters after the adapter is bound.

        On Newton, component states are allocated later, before solver-init callbacks.
        """

    def solver_init(self, context: NativeActuatorContext) -> None:
        """Bind solver-dependent resources after initialization, before graph capture.

        On host backends this runs after finalization with model/solver set to None;
        use the public articulation interface for backend-specific operations.
        """

    def reset(self, context: NativeActuatorContext, env_ids: Sequence[int] | slice, env_mask: wp.array | None) -> None:
        """Reset extra Lab state after component reset; env_mask takes precedence over env_ids."""


class _NativeActuatorLifecycle:
    """Own per-group hook instances and dispatch setup/reset outside the physics hot path."""

    def __init__(
        self,
        articulation: Any,
        collection: ActuatorCollection,
        actuator_cfgs: dict[str, ActuatorBaseCfg],
        actuators: list[Actuator],
        *,
        backend: str,
        control: Any,
        model: Any = None,
        dof_offset: int = 0,
        joint_user_to_backend: tuple[int, ...] | None = None,
    ):
        from ...sim.schemas.schemas_actuators import _native_actuator_registration  # noqa: PLC0415
        from ..actuator_base_cfg import _is_implicit_actuator_cfg  # noqa: PLC0415

        self._groups: list[tuple[NativeActuatorHooks, NativeActuatorContext]] = []
        stride = model.joint_dof_count // articulation.num_instances if model is not None else articulation.num_joints
        for name, cfg in actuator_cfgs.items():
            registration = _native_actuator_registration(cfg)
            if _is_implicit_actuator_cfg(cfg) or registration is None or registration.hooks_type is None:
                continue
            indices = collection._group_joint_indices[name]
            indices = (
                tuple(range(articulation.num_joints)[indices])
                if isinstance(indices, slice)
                else tuple(indices.tolist())
            )
            columns = [
                dof_offset + (joint_user_to_backend[i] if joint_user_to_backend is not None else i) for i in indices
            ]
            bindings = []
            for actuator in actuators:
                slots = tuple(np.flatnonzero(np.isin(actuator.indices.numpy() % stride, columns)).tolist())
                if slots:
                    bindings.append(NativeActuatorBinding(actuator, slots))
            context = NativeActuatorContext(
                cfg,
                name,
                articulation,
                collection,
                backend,
                tuple(collection._group_joint_names[name]),
                indices,
                tuple(bindings),
                control,
                model,
            )
            self._groups.append((registration.hooks_type(), context))
        self._dispatch("prepare")

    def _dispatch(self, phase: str, *args) -> None:
        for hooks, context in self._groups:
            try:
                getattr(hooks, phase)(context, *args)
            except Exception as error:
                error.add_note(f"Native actuator group '{context.group_name}', {phase} hook ({context.backend}).")
                raise

    def finalize(self, adapter: NewtonActuatorAdapter) -> None:
        for _, context in self._groups:
            context.adapter = adapter
        self._dispatch("finalize")

    def solver_init(self, solver: Any = None) -> None:
        for _, context in self._groups:
            context.solver = solver
        self._dispatch("solver_init")

    def reset(self, env_ids: Sequence[int] | slice, env_mask: wp.array | None) -> None:
        self._dispatch("reset", env_ids, env_mask)
