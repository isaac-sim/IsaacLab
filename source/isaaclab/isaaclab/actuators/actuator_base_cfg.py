# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from ..utils import configclass

if TYPE_CHECKING:
    from ..sim.schemas.schemas_actuators import ActuatorLayout


def _is_implicit_actuator_cfg(cfg: ActuatorBaseCfg) -> bool:
    """Return whether an actuator configuration resolves to an implicit actuator class.

    Reads the :attr:`~isaaclab.actuators.ActuatorBase.is_implicit_model` class flag.
    Lazily resolving string references participate through attribute forwarding.
    """
    return bool(getattr(cfg.class_type, "is_implicit_model", False))


@configclass
class ActuatorBaseCfg:
    """Configuration for default actuators in an articulation."""

    class_type: type = MISSING
    """The associated actuator class.

    The class should inherit from :class:`isaaclab.actuators.ActuatorBase`.
    """

    joint_names_expr: list[str] = MISSING
    """Articulation's joint names that are part of the group.

    Note:
        This can be a list of joint names or a list of regex expressions (e.g. ".*").
    """

    actuator_effort_limit: dict[str, float] | float | None = None
    """Actuator-model effort clipping limit [N or N·m, depending on joint type].

    The actuator's rated force/torque reflected at the joint. Explicit actuator models
    clip their computed effort with it; implicit actuators use it as the model-facing
    limit for effort telemetry. If None, an explicit actuator defaults to the authored/USD joint
    effort limit, or with ``use_newton_actuators`` to the limit of the joint's kept USD actuator when it
    has the model's clamp, and an implicit actuator tracks the live solver limit. It is not a solver
    limit; that is :attr:`joint_effort_limit`.

    :class:`~isaaclab.actuators.RemotizedPDActuator` instead uses the
    angle-dependent limits in its ``joint_parameter_lookup``.
    """

    actuator_velocity_limit: dict[str, float] | float | None = None
    """Velocity limit of the joints in the group. Defaults to None.

    This limit is used by the actuator model. If None, the limit is set to the value specified
    in the USD joint prim. With ``use_newton_actuators``, a DC motor or neural actuator keeps the
    velocity limit of the joint's USD actuator, and a new one has none; the Isaac Lab path requires a value.

    .. attention::

        This attribute describes the actuator's peak velocity, i.e. the actuator's rated speed
        reflected at the joint (after any gearbox). It populates the actuator data
        buffers (e.g. :attr:`~isaaclab.assets.ArticulationData.soft_joint_vel_limits`, read by
        velocity-limit terminations and rewards). Explicit models with speed-dependent limits,
        such as :class:`DCMotor`, also use it to clip effort. It is **not** pushed to the physics
        solver.

        Use :attr:`joint_velocity_limit` to request a solver-level hard clamp. A physical
        actuator limits joint speed through its torque curve rather than a kinematic clamp,
        so the two limits are resolved independently. When only
        :attr:`joint_velocity_limit` is set, it also serves as the joint velocity limit.
    """

    joint_effort_limit: dict[str, float] | float | None = None
    """Construction-time joint solver effort override [N or N·m, depending on joint type].

    The live value is owned by :class:`isaaclab.assets.ArticulationData`.
    """

    joint_velocity_limit: dict[str, float] | float | None = None
    """Construction-time requested joint solver velocity limit [m/s or rad/s, depending on joint type].

    The live value is owned by :class:`isaaclab.assets.ArticulationData`; enforcement is
    backend-dependent.
    """

    stiffness: dict[str, float] | float | None = MISSING
    """Stiffness gains (also known as p-gain) of the joints in the group.

    The behavior of the stiffness is different for implicit and explicit actuators. For implicit actuators,
    the stiffness gets set into the physics engine directly. For explicit actuators, the stiffness is used
    by the actuator model to compute the joint efforts.

    If None, the stiffness is set to the value from the USD joint prim. With ``use_newton_actuators``, an
    explicit actuator instead takes it from the joint's USD actuator, zero for a new one (see
    :ref:`USD actuator overrides <actuators-usd-override>`).
    """

    damping: dict[str, float] | float | None = MISSING
    """Damping gains (also known as d-gain) of the joints in the group.

    The behavior of the damping is different for implicit and explicit actuators. For implicit actuators,
    the damping gets set into the physics engine directly. For explicit actuators, the damping gain is used
    by the actuator model to compute the joint efforts.

    If None, the damping is set to the value from the USD joint prim. With ``use_newton_actuators``, an
    explicit actuator instead takes it from the joint's USD actuator, zero for a new one (see
    :ref:`USD actuator overrides <actuators-usd-override>`).
    """

    armature: dict[str, float] | float | None = None
    """Armature of the joints in the group. Defaults to None.

    The armature is directly added to the corresponding joint-space inertia. It helps improve the
    simulation stability by reducing the joint velocities.

    It is a physics engine solver parameter that gets set into the simulation.

    If None, the armature is set to the value from the USD joint prim.
    """

    friction: dict[str, float] | float | None = None
    """The static (Coulomb) joint friction effort of the joints in the group
    [N or N·m, depending on joint type]. Defaults to None.

    The solver applies a resisting effort of at most this magnitude against joint motion.

    If None, the joint static friction is set to the value from the USD joint prim.

    Note: Backends enforce this differently. PhysX holds the joint statically while the applied
    effort stays below this threshold, whereas Newton (MJWarp) enforces friction as a soft
    constraint that may allow slight creep below the threshold.
    """

    dynamic_friction: dict[str, float] | float | None = None
    """The dynamic (kinetic) joint friction effort of the joints in the group
    [N or N·m, depending on joint type]. Defaults to None.

    The solver applies a resisting effort of at most this magnitude while the joint is moving.

    If None, the joint dynamic friction is set to the value from the USD joint prim.
    """

    viscous_friction: dict[str, float] | float | None = None
    """The viscous joint friction coefficient of the joints in the group
    [N·s/m or N·m·s/rad, depending on joint type]. Defaults to None.

    The solver applies a resisting effort proportional to the joint velocity with this coefficient.

    If None, the joint viscous friction is set to the value from the USD joint prim.
    """

    def get_native_actuator_layout(self) -> ActuatorLayout | None:
        """Return this config's stock config-to-USD layout, or None when none is available.

        Override for a custom explicit model, or return None to declare that a config cannot
        run natively. Extend the result from ``super()``
        to retain stock fields, defaults, and component behavior. Register native components with
        ``newton.actuators.register_actuator_component``. Newton owns component setup,
        execution and state/reset; this method only declares how Lab config fields map to USD.
        The layout's actuator class must match this config's ``class_type`` exactly.
        """
        from ..sim.schemas.schemas_actuators import _builtin_actuator_layout  # noqa: PLC0415

        return _builtin_actuator_layout(self)
