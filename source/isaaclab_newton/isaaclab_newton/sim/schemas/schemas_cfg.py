# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from collections.abc import Callable
from typing import ClassVar, Literal

from isaaclab.sim.schemas.schemas_cfg import (
    ArticulationRootBaseCfg,
    ArticulationRootFragment,
    CollisionBaseCfg,
    CollisionFragment,
    DeformableBodyPropertiesBaseCfg,
    FixedTendonFragment,
    JointDriveBaseCfg,
    JointDriveFragment,
    MeshCollisionBaseCfg,
    MeshCollisionFragment,
    RigidBodyBaseCfg,
    RigidBodyFragment,
    deprecated_schema_cfg,
)
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg
from isaaclab.utils import configclass


def mujoco_collision_cfg_for_load(
    mass: float,
    force: float,
    max_depth: float,
    *,
    friction: float = 1.0,
    cone: Literal["pyramidal", "elliptic"] = "pyramidal",
    impratio: float = 1.0,
    stiffness: float = 2.5e3,
    num_contacts: int = 4,
) -> MujocoCollisionCfg:
    """Return contact settings that limit how far a force sinks into a light body.

    Use it on objects that a robot grips. With the default settings, a 15 N gripper closes right through an object of
    a few grams, and the object can still be carried along as if it had been grasped. The limit follows
    :func:`predict_contact_depth`, so the depth exceeds it if the fingers are not much heavier than the object.

    .. note::
        Stiffer settings come with a contact priority of 1, because MuJoCo otherwise averages them with those of the
        other body. In contacts with bodies of a lower priority, the friction of the object then applies instead of
        the larger friction of the two. Bodies of a higher priority keep their own settings.

    Args:
        mass: Mass of the object [kg].
        force: Largest force that presses on it, such as the largest force of the gripper [N].
        max_depth: Depth to stay near or below on each side of the object [m], for example 5 % of its thickness.
        friction: Largest sliding friction of the object and the bodies that press on it. Only matters for a pyramidal
            cone.
        cone: Friction cone of the solver, :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.cone`.
        impratio: Impedance ratio of the solver, :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.impratio`. Only
            matters for a pyramidal cone.
        stiffness: Contact stiffness of the shape, :attr:`~isaaclab_newton.physics.NewtonShapeCfg.ke`.
        num_contacts: Number of contact points that share the force.

    Returns:
        A fragment for the object's ``collision_props``. It changes nothing if the default settings are stiff enough.

    Raises:
        ValueError: If an argument is not positive and finite, or if the depth needs an impedance above MuJoCo's limit
            of 0.9999.
    """

    def depth(impedance: float) -> float:
        return predict_contact_depth(
            mass,
            force,
            impedance=impedance,
            friction=friction,
            cone=cone,
            impratio=impratio,
            stiffness=stiffness,
            num_contacts=num_contacts,
        )

    if not (math.isfinite(max_depth) and max_depth > 0.0):
        raise ValueError(f"The depth must be positive and finite, but is {max_depth}.")
    # The default impedance rises from 0.9 to 0.95 over the first millimeter.
    if depth(0.9) <= max_depth:
        return MujocoCollisionCfg()
    impedance = max(0.95, 1.0 - max_depth / depth(0.0))
    if impedance > 0.9999:
        raise ValueError(
            f"A force of {force:g} N sinks at least {1.0e3 * depth(0.9999):.2g} mm into a body of {1.0e3 * mass:g} g."
            " Accept a larger depth, limit the force, or raise the contact stiffness."
        )
    return MujocoCollisionCfg(solimp=(impedance, impedance, 0.001, 0.5, 2.0), priority=1)


def predict_contact_depth(
    mass: float,
    force: float,
    *,
    impedance: float = 0.95,
    friction: float = 1.0,
    cone: Literal["pyramidal", "elliptic"] = "pyramidal",
    impratio: float = 1.0,
    stiffness: float = 2.5e3,
    num_contacts: int = 4,
) -> float:
    """Predict how far a resting force sinks into a light body with MuJoCo's soft contacts.

    MuJoCo scales the softness of a contact by the inverse mass of the bodies it joins, so the depth grows with the
    ratio of force to mass:

    .. math::

        depth = c \\cdot \\frac{force}{num\\_contacts} \\cdot \\frac{1 - impedance}{mass \\cdot stiffness}

    The factor :math:`c` is 1 for an elliptic friction cone. For a pyramidal cone with friction in the two sliding
    directions, MuJoCo's default, it is :math:`friction^2 (1 + friction^2) / (2 \\cdot impratio)`.

    The prediction holds for depths above the width of the impedance curve, 1 mm by default, and for a second body
    that is much heavier than the first. A light second body, such as a small finger, adds to the depth.

    Args:
        mass: Mass of the lighter body [kg].
        force: Force that presses on it, such as the largest force of a gripper [N].
        impedance: Largest contact impedance, the second entry of :attr:`MujocoCollisionCfg.solimp`.
        friction: Sliding friction of the contact. Only matters for a pyramidal cone.
        cone: Friction cone of the solver, :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.cone`.
        impratio: Impedance ratio of the solver, :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.impratio`. Only
            matters for a pyramidal cone.
        stiffness: Contact stiffness of the shape, :attr:`~isaaclab_newton.physics.NewtonShapeCfg.ke`.
        num_contacts: Number of contact points that share the force.

    Returns:
        The depth on each side of the body [m].

    Raises:
        ValueError: If an argument is not positive and finite, or if the cone is unknown.
    """
    if not all(math.isfinite(v) and v > 0 for v in (mass, force, friction, impratio, stiffness, num_contacts)):
        raise ValueError("Mass, force, friction, impratio, stiffness and num_contacts must be positive and finite.")
    if cone not in ("pyramidal", "elliptic"):
        raise ValueError(f"The friction cone must be 'pyramidal' or 'elliptic', but is '{cone}'.")
    factor = 1.0 if cone == "elliptic" else friction**2 * (1.0 + friction**2) / (2.0 * impratio)
    return factor * force / num_contacts * (1.0 - impedance) / (mass * stiffness)


@deprecated_schema_cfg("[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...)]")
@configclass
class NewtonRigidBodyPropertiesCfg(RigidBodyBaseCfg):
    """Newton-targeted rigid body properties.

    Base class for cfgs that author rigid-body attributes consumed by any of
    Newton's solver options (MuJoCo, XPBD, Featherstone, Semi-implicit, Kamino).
    Newton has no native ``newton:*`` rigid-body attributes today, so this class
    is currently empty — solver-specific subclasses (e.g.,
    :class:`MujocoRigidBodyPropertiesCfg`) carry the actual fields.

    The ``newton:`` namespace is reserved here so future Newton-native
    rigid-body fields can be added without an API change.

    See :meth:`~isaaclab.sim.schemas.modify_rigid_body_properties` for more information.

    .. deprecated:: 3.1
        Use rigid-body fragments in the spawner's ``rigid_props`` slot instead:
        :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg` for the ``physics:*`` fields and
        :class:`~isaaclab_ov.sim.schemas.PhysxRigidBodyCfg` for the inherited
        ``disable_gravity``, whose only USD home is ``physxRigidBody:disableGravity`` (Newton's
        importer reads it). This class carries no ``mjc:*`` field; add
        :class:`MujocoRigidBodyCfg` only for ``gravcomp``. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = None


@deprecated_schema_cfg(
    "an empty deformable slot on the spawner (surface_deformable_props=[] if its physics_material is a"
    " surface deformable material, else volume_deformable_props=[]); the class carries no fields"
)
@configclass
class NewtonDeformableBodyPropertiesCfg(DeformableBodyPropertiesBaseCfg):
    """Newton-specific properties to apply to a deformable body.

    Currently empty. Backend-specific fields can be added here when Newton exposes
    a registered deformable body property schema.

    The ``newton:`` namespace is reserved here so future Newton-native
    deformable-body fields can be added without an API change.

    See :meth:`~isaaclab.sim.schemas.modify_deformable_body_properties` for more information.

    .. deprecated:: 3.1
        This class carries no fields, so it has no replacement fragment. Set the spawner's
        ``surface_deformable_props`` slot to an empty list when the spawner's ``physics_material``
        is a surface deformable material and ``volume_deformable_props`` otherwise, which is the
        type the legacy ``deformable_props`` field derived. An empty slot still creates the
        deformable body. The active physics backend now selects the deformable schemas; this
        class used to select Newton's schemas itself. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = None
    _usd_field_exceptions: ClassVar[dict] = {}


@deprecated_schema_cfg("[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...), MujocoRigidBodyCfg(...)]")
@configclass
class MujocoRigidBodyPropertiesCfg(NewtonRigidBodyPropertiesCfg):
    """MuJoCo-solver-specific rigid body properties.

    Extends :class:`NewtonRigidBodyPropertiesCfg` with body-level gravity
    compensation, consumed only when running Newton's MuJoCo solver.

    See :meth:`~isaaclab.sim.schemas.modify_rigid_body_properties` for more information.

    .. note::
        If the values are None, they are not modified.

    .. deprecated:: 3.1
        Pass ``[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...), MujocoRigidBodyCfg(...)]`` in
        the spawner's ``rigid_props`` slot instead:
        :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg` carries the inherited
        ``rigid_body_enabled`` / ``kinematic_enabled``,
        :class:`~isaaclab_ov.sim.schemas.PhysxRigidBodyCfg` the inherited ``disable_gravity``,
        and :class:`MujocoRigidBodyCfg` the ``mjc:gravcomp`` field defined here. Naming only
        :class:`MujocoRigidBodyCfg` would silently drop the inherited fields. This class will be
        removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "mjc"
    _usd_applied_schema: ClassVar[str | None] = None

    gravcomp: float | None = None
    """Gravity compensation scale for the body [dimensionless].

    ``0.0`` = no compensation; ``1.0`` = full compensation.
    Written to ``mjc:gravcomp`` on the rigid-body prim.
    Body-level gravcomp must be set for joint-level actuatorgravcomp to have any effect.
    """


@configclass
class MujocoRigidBodyCfg(RigidBodyFragment):
    """``mjc:*`` rigid-body attributes for Newton's MuJoCo solver.

    A single-namespace fragment (see :class:`~isaaclab.sim.schemas.SchemaFragment`) carrying
    body-level gravity compensation. The ``mjc`` namespace has no applied schema; the
    ``UsdPhysics.RigidBodyAPI`` anchor is applied by
    :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`.

    .. note::
        A ``newton:*`` rigid-body fragment is reserved but currently empty (Newton has no native
        ``newton:`` rigid-body attributes today).
    """

    _usd_namespace: ClassVar[str | None] = "mjc"
    _usd_applied_schema: ClassVar[str | None] = None

    gravcomp: float | None = None
    """Gravity compensation scale for the body [dimensionless].

    ``0.0`` = no compensation; ``1.0`` = full compensation. Written to ``mjc:gravcomp``. Body-level
    gravcomp must be set for joint-level ``actuatorgravcomp`` to have any effect.
    """


@configclass
class MujocoJointCfg(JointDriveFragment):
    """``mjc:*`` joint attributes for Newton's MuJoCo solver from ``MjcJointAPI``.

    A single-namespace fragment (see :class:`~isaaclab.sim.schemas.SchemaFragment`) carrying
    joint-level gravity compensation. Applied alongside
    :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` via
    :func:`~isaaclab.sim.schemas.apply_joint_drive_properties`. It overrides :attr:`func` with
    :func:`~isaaclab_newton.sim.schemas.apply_mujoco_joint`, which writes the ``mjc:*`` attributes
    and enforces the body-level gravcomp coupling that joint-level ``actuatorgravcomp`` requires.
    """

    _usd_namespace: ClassVar[str | None] = "mjc"
    _usd_applied_schema: ClassVar[str | None] = "MjcJointAPI"

    # Custom applier: writes the mjc:* joint attrs and, when ``actuatorgravcomp`` is requested, flips
    # body-level ``mjc:gravcomp`` on the joint's child body (the coupling lives in the backend applier
    # so the core spawner stays backend-free). See :func:`~isaaclab_newton.sim.schemas.apply_mujoco_joint`.
    func: Callable | str = "isaaclab_newton.sim.schemas:apply_mujoco_joint"

    actuatorgravcomp: bool | None = None
    """Route gravity compensation forces through the actuator channel.

    When ``True``, compensation forces go to ``qfrc_actuator`` (subject to force limits).
    Requires body-level :attr:`MujocoRigidBodyCfg.gravcomp`. Written to ``mjc:actuatorgravcomp``
    via ``MjcJointAPI``.
    """


@configclass
class NewtonJointCfg(JointDriveFragment):
    """``newton:*`` joint attributes for Newton from ``NewtonJointAPI``.

    A single-namespace fragment (see :class:`~isaaclab.sim.schemas.SchemaFragment`) carrying the
    joint-limit spring. Applied alongside :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` via
    :func:`~isaaclab.sim.schemas.apply_joint_drive_properties`. A limit without these attributes uses
    Newton's default spring.

    .. note::
        If the values are None, they are not modified.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonJointAPI"

    limit_stiffness: float | None = None
    """Stiffness of the joint-limit spring [N/m or N·m/deg].

    ``inf`` requests a hard limit where the solver supports one. Written to ``newton:limitStiffness``.
    """

    limit_damping: float | None = None
    """Damping of the joint-limit spring [N·s/m or N·m·s/deg].

    Written to ``newton:limitDamping``.
    """


@deprecated_schema_cfg("[UsdPhysicsDriveCfg(...), PhysxJointCfg(...)] (and set ensure_drives_exist on the spawner cfg)")
@configclass
class NewtonJointDrivePropertiesCfg(JointDriveBaseCfg):
    """Newton-targeted joint drive properties.

    Base class for cfgs that author joint-drive attributes consumed by any of
    Newton's solver options. Newton has no native ``newton:*`` joint-drive
    attributes today, so this class is currently empty — solver-specific
    subclasses (e.g., :class:`MujocoJointDrivePropertiesCfg`) carry the actual
    fields.

    The ``newton:`` namespace is reserved here so future Newton-native
    joint-drive fields can be added without an API change.

    See :meth:`~isaaclab.sim.schemas.modify_joint_drive_properties` for more information.

    .. deprecated:: 3.1
        Use joint-drive fragments in the spawner's ``joint_drive_props`` slot instead:
        :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` for the ``UsdPhysics.DriveAPI`` fields
        (``drive_type``, ``stiffness``, ``damping``, ``max_force``) and
        :class:`~isaaclab_ov.sim.schemas.PhysxJointCfg` for ``max_joint_velocity``, whose only
        USD home is ``physxJoint:maxJointVelocity``. This class carries no ``mjc:*`` field; add
        :class:`MujocoJointCfg` only for ``actuatorgravcomp``. ``ensure_drives_exist`` has no
        fragment: it is a field on the spawner cfg. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = None


@deprecated_schema_cfg(
    "[UsdPhysicsDriveCfg(...), PhysxJointCfg(...), MujocoJointCfg(...)] (and set ensure_drives_exist on"
    " the spawner cfg)"
)
@configclass
class MujocoJointDrivePropertiesCfg(NewtonJointDrivePropertiesCfg):
    """MuJoCo-solver-specific joint drive properties.

    Extends :class:`NewtonJointDrivePropertiesCfg` with joint-level gravity
    compensation routing, consumed only when running Newton's MuJoCo solver.

    See :meth:`~isaaclab.sim.schemas.modify_joint_drive_properties` for more information.

    .. note::
        If the values are None, they are not modified.

    .. deprecated:: 3.1
        Pass ``[UsdPhysicsDriveCfg(...), PhysxJointCfg(...), MujocoJointCfg(...)]`` in the
        spawner's ``joint_drive_props`` slot instead:
        :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` carries the inherited
        ``UsdPhysics.DriveAPI`` fields, :class:`~isaaclab_ov.sim.schemas.PhysxJointCfg` the
        inherited ``max_joint_velocity``, and :class:`MujocoJointCfg` the ``mjc:actuatorgravcomp``
        field defined here. ``ensure_drives_exist`` has no fragment: it is a field on the spawner
        cfg. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "mjc"
    _usd_applied_schema: ClassVar[str | None] = "MjcJointAPI"

    actuatorgravcomp: bool | None = None
    """Route gravity compensation forces through the actuator channel.

    When ``True``, compensation forces go to ``qfrc_actuator`` (subject to force limits).
    Requires body-level :attr:`MujocoRigidBodyPropertiesCfg.gravcomp`.
    Written to ``mjc:actuatorgravcomp`` via ``MjcJointAPI``.
    """


@configclass
class MujocoCollisionCfg(CollisionFragment):
    """``mjc:*`` per-collider attributes for Newton's MuJoCo solver.

    These attributes tune the MuJoCo contact model on each collision shape. They are applied
    alongside :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg` via
    :func:`~isaaclab.sim.schemas.apply_collision_properties`.

    The fragment overrides :attr:`func` with
    :func:`~isaaclab_newton.sim.schemas.apply_mujoco_collision` because ``solimp`` and ``solref``
    are authored as fixed-length USD arrays.

    .. note::
        If a value is ``None``, the corresponding attribute is not modified and Newton uses the
        imported value or the MuJoCo default.
    """

    _usd_namespace: ClassVar[str | None] = "mjc"
    _usd_applied_schema: ClassVar[str | None] = None

    func: Callable | str = "isaaclab_newton.sim.schemas:apply_mujoco_collision"

    condim: Literal[1, 3, 4, 6] | None = None
    """Number of dimensions in the contact friction cone [dimensionless].

    ``1`` is frictionless, ``3`` adds tangential friction, ``4`` adds torsional friction, and
    ``6`` adds rolling friction. Written to ``mjc:condim``. Defaults to ``3`` in Newton when the
    attribute is not authored.
    """

    group: int | None = None
    """MuJoCo geometry group [dimensionless].

    Written to ``mjc:group``. Valid values are 0 through 5. This grouping controls MuJoCo
    visualization and inertia-inference selection; it is not an Isaac Lab collision-filter group.
    """

    priority: int | None = None
    """Contact-parameter precedence for this collider [dimensionless].

    Written to ``mjc:priority``. When two colliders have different priorities, MuJoCo uses the
    higher-priority collider's contact parameters. Values must be non-negative.
    """

    solimp: tuple[float, float, float, float, float] | None = None
    """Contact impedance parameters ``(dmin, dmax, width, midpoint, power)``.

    Component units are [dimensionless, dimensionless, m, dimensionless, dimensionless].
    Written to ``mjc:solimp`` as a five-element array. Newton defaults to
    ``(0.9, 0.95, 0.001, 0.5, 2.0)`` when the attribute is not authored.
    """

    solref: tuple[float, float] | None = None
    """Contact reference parameters.

    In positive format, the components are ``(time_constant [s], damping_ratio [dimensionless])``.
    In non-positive direct format, they are ``(-stiffness [s^-2], -damping [s^-1])``. Written to
    ``mjc:solref`` as a two-element array.
    """


@configclass
class NewtonCollisionCfg(CollisionFragment):
    """``newton:*`` collision attributes for Newton's contact pipeline.

    A single-namespace fragment (see :class:`~isaaclab.sim.schemas.SchemaFragment`) carrying
    Newton-native contact-geometry attributes (``NewtonCollisionAPI``). Applied alongside
    :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg` via
    :func:`~isaaclab.sim.schemas.apply_collision_properties`.

    .. note::
        The contact / rest offsets live on :class:`~isaaclab_ov.sim.schemas.PhysxCollisionCfg`
        as ``physxCollision:*`` fields; Newton reads them via its PhysX-bridge resolver, so they
        are not duplicated here.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonCollisionAPI"

    contact_margin: float | None = None
    """Outward inflation of the collision surface [m].

    Extends the effective collision surface outward. Sum of both bodies' margins is used for
    collision detection. Essential for thin shells and cloth. Written to ``newton:contactMargin``
    via ``NewtonCollisionAPI``. Range: [0, inf).
    """

    contact_gap: float | None = None
    """Additional contact detection gap [m].

    AABBs are expanded by this value; contacts are detected earlier to avoid tunneling. Written to
    ``newton:contactGap`` via ``NewtonCollisionAPI``. Set to ``-inf`` to use Newton's builder
    default. Range: [0, inf).
    """


@configclass
class MPMCollisionCfg(CollisionFragment):
    """Per-shape MPM collider properties, authored before Newton imports and replicates the colliders.

    Newton reads these attributes when it builds the model; values authored afterwards are ignored by the running
    solver.

    Each field is written to ``newton:mpm:collider_<field>`` and only affects MPM particles; rigid-body contacts
    are unchanged. Every value must be finite and non-negative.

    ``None`` writes nothing, like every other schema fragment, so an asset's authored value or Newton's own default
    applies; each field documents that default. Newton marks "inherit" with a negative sentinel, which is not a
    meaningful value to author, and zero is an explicit value, so ``None`` is the only default that changes nothing.

    Compose with :class:`NewtonCollisionCfg` in a spawner's ``collision_props`` slot, or target existing
    colliders with :func:`~isaaclab.sim.schemas.apply_collision_properties`. The builder carries these
    attributes through cloning and finalization; solvers only consume them.
    """

    _usd_namespace: ClassVar[str | None] = "newton:mpm"
    _usd_attribute_format: ClassVar[str | None] = "collider_{}"

    margin: float | None = None
    """Outward collision margin [m]. Unset, Newton uses the shape's rigid contact margin."""

    friction: float | None = None
    """Coulomb friction coefficient. Unset, Newton uses the shape's friction and friction mode."""

    adhesion: float | None = None
    """Adhesion [Pa]. Unset, Newton uses no adhesion."""

    projection_threshold: float | None = None
    """Penetration [m] allowed before particles are projected out. Unset, Newton scales it with the voxel size."""

    def validate_config(self) -> None:
        values = {
            "margin": self.margin,
            "friction": self.friction,
            "adhesion": self.adhesion,
            "projection_threshold": self.projection_threshold,
        }
        for name, value in values.items():
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"MPMCollisionCfg.{name} must be finite and non-negative.")


@deprecated_schema_cfg(
    "[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)] (and move"
    " mesh_collision_property to the spawner's mesh_collision_props slot)"
)
@configclass
class NewtonCollisionPropertiesCfg(CollisionBaseCfg):
    """Newton-specific collision properties.

    Extends :class:`~isaaclab.sim.schemas.CollisionBaseCfg` with Newton-native
    contact geometry attributes.

    See :meth:`~isaaclab.sim.schemas.modify_collision_properties` for more information.

    .. note::
        If the values are None, they are not modified.

    .. deprecated:: 3.1
        Pass ``[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)]`` in
        the spawner's ``collision_props`` slot instead:
        :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg` carries ``collision_enabled``,
        :class:`~isaaclab_ov.sim.schemas.PhysxCollisionCfg` the inherited ``contact_offset`` /
        ``rest_offset``, and :class:`NewtonCollisionCfg` the ``newton:*`` fields defined here. The
        nested ``mesh_collision_property`` has no fragment: pass the mesh-collision fragments in
        the spawner's ``mesh_collision_props`` slot instead. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonCollisionAPI"

    contact_margin: float | None = None
    """Outward inflation of the collision surface [m].

    Extends the effective collision surface outward. Sum of both bodies' margins is
    used for collision detection. Essential for thin shells and cloth.
    Written to ``newton:contactMargin`` via ``NewtonCollisionAPI``.
    Range: [0, inf).
    """

    contact_gap: float | None = None
    """Additional contact detection gap [m].

    AABBs are expanded by this value; contacts detected earlier to avoid tunneling.
    Written to ``newton:contactGap`` via ``NewtonCollisionAPI``.
    Set to ``-inf`` to use Newton's builder default. Range: [0, inf).
    """


@deprecated_schema_cfg(
    "[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)] in the spawner's"
    " collision_props slot and [UsdPhysicsMeshCollisionCfg(...), NewtonMeshCollisionCfg(...)] (plus any"
    " mesh_collision_property) in its mesh_collision_props slot"
)
@configclass
class NewtonMeshCollisionPropertiesCfg(NewtonCollisionPropertiesCfg, MeshCollisionBaseCfg):
    """Newton-specific mesh collision properties.

    Extends :class:`NewtonCollisionPropertiesCfg` with convex-hull vertex limit.

    See :meth:`~isaaclab.sim.schemas.modify_mesh_collision_properties` for more information.

    .. note::
        If the values are None, they are not modified.

    .. deprecated:: 3.1
        Pass :class:`NewtonMeshCollisionCfg` together with
        :class:`~isaaclab.sim.schemas.UsdPhysicsMeshCollisionCfg` (for ``mesh_approximation_name``)
        in the spawner's ``mesh_collision_props`` slot, and the inherited collision fields as
        ``[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)]`` in the
        ``collision_props`` slot. Naming only :class:`NewtonMeshCollisionCfg` would silently drop
        the inherited fields. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonMeshCollisionAPI"

    max_hull_vertices: int | None = None
    """Maximum vertices in the convex hull approximation [dimensionless].

    Only relevant when ``physics:approximation = "convexHull"``.
    Written to ``newton:maxHullVertices`` via ``NewtonMeshCollisionAPI``.
    Set to ``-1`` to use as many vertices as needed for a perfect hull.
    """


@deprecated_schema_cfg(
    "[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)] in the spawner's"
    " collision_props slot and NewtonSDFCollisionCfg(...) (plus any mesh_collision_property) in its"
    " mesh_collision_props slot"
)
@configclass
class NewtonSDFCollisionPropertiesCfg(NewtonCollisionPropertiesCfg):
    """Newton-specific SDF and hydroelastic collision properties.

    Extends :class:`NewtonCollisionPropertiesCfg` with SDF generation and
    hydroelastic-contact attributes consumed by Newton's USD importer.

    See :meth:`~isaaclab.sim.schemas.modify_collision_properties` for more information.

    .. note::
        If the values are None, they are not modified.

    .. deprecated:: 3.1
        Pass :class:`NewtonSDFCollisionCfg` in the spawner's ``mesh_collision_props`` slot, and the
        inherited collision fields as
        ``[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)]`` in the
        ``collision_props`` slot. Naming only :class:`NewtonSDFCollisionCfg` would silently drop the
        inherited fields. Like this class, :class:`NewtonSDFCollisionCfg` authors no
        ``physics:approximation`` token: Newton's USD importer enables SDF generation from
        ``NewtonSDFCollisionAPI`` itself and ignores the token on such a collider, so an asset's
        authored token is left as is. This class will be removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonSDFCollisionAPI"

    sdf_max_resolution: int | None = None
    """Maximum SDF grid dimension.

    Newton requires this value to be divisible by 8. If
    :attr:`sdf_target_voxel_size` is also authored, Newton uses the target voxel
    size and ignores this resolution.
    Written to ``newton:sdfMaxResolution`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_narrow_band_inner: float | None = None
    """Inner narrow-band distance for SDF generation [m].

    Written to ``newton:sdfNarrowBandInner`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_narrow_band_outer: float | None = None
    """Outer narrow-band distance for SDF generation [m].

    Written to ``newton:sdfNarrowBandOuter`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_target_voxel_size: float | None = None
    """Target SDF voxel size [m].

    Takes precedence over :attr:`sdf_max_resolution` in Newton's USD importer.
    Written to ``newton:sdfTargetVoxelSize`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_texture_format: Literal["uint8", "uint16", "float32"] | None = None
    """Subgrid texture storage format for generated SDFs.

    Written to ``newton:sdfTextureFormat`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_padding: float | None = None
    """SDF AABB padding [m].

    Written to ``newton:sdfPadding`` via ``NewtonSDFCollisionAPI``.
    """

    hydroelastic_enabled: bool | None = None
    """Whether Newton should use SDF-based hydroelastic contacts for this shape.

    Both participating collision shapes must enable hydroelastic contacts for
    Newton to use this path. Written to ``newton:hydroelasticEnabled`` via
    ``NewtonSDFCollisionAPI``.
    """

    hydroelastic_stiffness: float | None = None
    """Hydroelastic contact stiffness.

    Written to ``newton:hydroelasticStiffness`` via ``NewtonSDFCollisionAPI``.
    """


# -------------------------------------------------------------------------------------
# Mesh-collision cooking fragments (single-namespace; Newton cooking add-on schemas).
#
# Each fragment owns the ``newton`` namespace + its applied schema, dispatched via ``apply_namespaced``.
# They author no ``mesh_approximation_name`` (the token is set by the PhysX/USD fragment in the same
# list), so they only tune Newton-native cooking attributes.
# -------------------------------------------------------------------------------------


@configclass
class NewtonMeshCollisionCfg(MeshCollisionFragment):
    """``newton:maxHullVertices`` mesh-cooking attribute from ``NewtonMeshCollisionAPI``.

    A single-namespace fragment (see :class:`~isaaclab.sim.schemas.SchemaFragment`) carrying
    Newton's convex-hull vertex limit. Dispatched alongside the USD/PhysX mesh-collision fragments
    via :func:`~isaaclab.sim.schemas.apply_mesh_collision_properties`.

    .. note::
        If the values are None, they are not modified.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonMeshCollisionAPI"

    max_hull_vertices: int | None = None
    """Maximum vertices in the convex hull approximation [dimensionless].

    Only relevant when ``physics:approximation = "convexHull"``.
    Written to ``newton:maxHullVertices`` via ``NewtonMeshCollisionAPI``.
    Set to ``-1`` to use as many vertices as needed for a perfect hull.
    """


@configclass
class NewtonSDFCollisionCfg(MeshCollisionFragment):
    """``newton:*`` SDF and hydroelastic mesh-cooking attributes from ``NewtonSDFCollisionAPI``.

    A single-namespace fragment carrying Newton SDF generation and hydroelastic-contact attributes
    consumed by Newton's USD importer. Mirrors the legacy
    :class:`NewtonSDFCollisionPropertiesCfg`. Dispatched alongside the USD/PhysX mesh-collision
    fragments via :func:`~isaaclab.sim.schemas.apply_mesh_collision_properties`.

    The fragment authors no ``physics:approximation`` token: Newton's USD importer enables SDF
    generation from ``NewtonSDFCollisionAPI`` itself and ignores the token on such a collider.

    .. note::
        If the values are None, they are not modified.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonSDFCollisionAPI"

    sdf_max_resolution: int | None = None
    """Maximum SDF grid dimension [dimensionless].

    Newton requires this value to be divisible by 8. If :attr:`sdf_target_voxel_size` is also
    authored, Newton uses the target voxel size and ignores this resolution.
    Written to ``newton:sdfMaxResolution`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_narrow_band_inner: float | None = None
    """Inner narrow-band distance for SDF generation [m].

    Written to ``newton:sdfNarrowBandInner`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_narrow_band_outer: float | None = None
    """Outer narrow-band distance for SDF generation [m].

    Written to ``newton:sdfNarrowBandOuter`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_target_voxel_size: float | None = None
    """Target SDF voxel size [m].

    Takes precedence over :attr:`sdf_max_resolution` in Newton's USD importer.
    Written to ``newton:sdfTargetVoxelSize`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_texture_format: Literal["uint8", "uint16", "float32"] | None = None
    """Subgrid texture storage format for generated SDFs.

    Written to ``newton:sdfTextureFormat`` via ``NewtonSDFCollisionAPI``.
    """

    sdf_padding: float | None = None
    """SDF AABB padding [m].

    Written to ``newton:sdfPadding`` via ``NewtonSDFCollisionAPI``.
    """

    hydroelastic_enabled: bool | None = None
    """Whether Newton should use SDF-based hydroelastic contacts for this shape.

    Both participating collision shapes must enable hydroelastic contacts for Newton to use this
    path. Written to ``newton:hydroelasticEnabled`` via ``NewtonSDFCollisionAPI``.
    """

    hydroelastic_stiffness: float | None = None
    """Hydroelastic contact stiffness.

    Written to ``newton:hydroelasticStiffness`` via ``NewtonSDFCollisionAPI``.
    """


@configclass
class NewtonMaterialPropertiesCfg(RigidBodyMaterialBaseCfg):
    """Newton-specific rigid body material properties.

    Extends :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg`
    with Newton-native friction attributes.

    See :meth:`~isaaclab.sim.spawners.materials.spawn_rigid_body_material` for more information.

    .. note::
        If the values are None, they are not modified.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonMaterialAPI"
    _usd_field_exceptions: ClassVar[dict] = {}

    torsional_friction: float | None = None
    """Torsional friction coefficient (resistance to spinning at a contact point) [dimensionless].

    Written to ``newton:torsionalFriction`` via ``NewtonMaterialAPI``.
    Range: [0, inf).
    """

    rolling_friction: float | None = None
    """Rolling friction coefficient (resistance to rolling motion) [dimensionless].

    Written to ``newton:rollingFriction`` via ``NewtonMaterialAPI``.
    Range: [0, inf).
    """

    contact_stiffness: float | None = None
    """Contact normal-force stiffness [N/m].

    Writes ``newton:contactStiffness``. Replaces the deprecated per-shape ``ke`` contact parameter;
    used by the SemiImplicit, Featherstone, MuJoCo, and VBD solvers.
    """

    contact_damping: float | None = None
    """Contact normal-force damping coefficient [N·s/m].

    Writes ``newton:contactDamping``. Replaces the deprecated per-shape ``kd`` contact parameter;
    used by the SemiImplicit, Featherstone, MuJoCo, and VBD solvers.
    """

    contact_friction_gain: float | None = None
    """Friction-force stiffness gain used by the tangential (friction) contact response [N·s/m].

    Writes ``newton:contactFrictionGain``. Replaces the deprecated per-shape ``kf`` contact
    parameter; used by the SemiImplicit and Featherstone solvers.
    """

    contact_adhesion: float | None = None
    """Contact adhesion distance: shapes closer than this threshold experience an attractive
    (adhesive) force [m].

    Writes ``newton:contactAdhesion``. Replaces the deprecated per-shape ``ka`` contact parameter;
    used by the SemiImplicit and Featherstone solvers.
    """


@configclass
class MujocoFixedTendonCfg(FixedTendonFragment):
    """``mjc:*`` fixed-tendon attributes for a ``MjcTendon`` prim.

    Newton's MuJoCo solver supports fixed tendons. This fragment tunes the spring stiffness and
    damping read from a ``MjcTendon`` prim; limit response is configured separately in MuJoCo.
    Overrides :attr:`func` with a custom applier
    (:func:`~isaaclab_newton.sim.schemas.apply_mujoco_fixed_tendon`) that gates on the ``MjcTendon``
    prim type. Can be combined with
    :class:`~isaaclab_ov.sim.schemas.PhysxTendonAxisRootCfg` in the same fragment list passed to
    :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties`, which dispatches each fragment to
    its own applier independently.
    """

    # Not namespace-driven: the custom applier gates on the ``MjcTendon`` prim type and writes the
    # ``mjc:*`` attributes itself, so ``_usd_namespace`` stays ``None`` -- this also guards against
    # accidentally routing the fragment through the generic ``apply_namespaced``.
    _usd_namespace: ClassVar[str | None] = None
    _usd_applied_schema: ClassVar[str | None] = None

    func: Callable | str = "isaaclab_newton.sim.schemas:apply_mujoco_fixed_tendon"

    stiffness: float | None = None
    """Spring stiffness term acting on the tendon's length [N/m]."""

    damping: float | None = None
    """Damping term acting on the tendon length [N·s/m]."""


@deprecated_schema_cfg(
    "[PhysxArticulationCfg(...), NewtonArticulationCfg(...)] (and set fix_root_link on the spawner cfg)"
)
@configclass
class NewtonArticulationRootPropertiesCfg(ArticulationRootBaseCfg):
    """Newton-specific articulation root properties.

    Extends :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg` with
    Newton-native self-collision control.

    See :meth:`~isaaclab.sim.schemas.modify_articulation_root_properties` for more information.

    .. note::
        If the values are None, they are not modified.

    .. deprecated:: 3.1
        Pass ``[PhysxArticulationCfg(...), NewtonArticulationCfg(...)]`` in the spawner's
        ``articulation_props`` slot instead:
        :class:`~isaaclab_ov.sim.schemas.PhysxArticulationCfg` carries the inherited
        ``articulation_enabled``, whose only USD home is
        ``physxArticulation:articulationEnabled``, and :class:`NewtonArticulationCfg` the
        ``newton:selfCollisionEnabled`` field defined here. The non-USD ``fix_root_link`` flag has
        no fragment: it is a field on the spawner cfg and the ``fix_root_link`` argument of
        :func:`~isaaclab.sim.schemas.apply_articulation_root_properties`. This class will be
        removed in 3.2.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonArticulationRootAPI"

    self_collision_enabled: bool | None = None
    """Whether self-collisions between bodies in this articulation are enabled.

    Written to ``newton:selfCollisionEnabled`` via ``NewtonArticulationRootAPI``.
    Newton's resolver checks this native attribute first before falling back to
    ``physxArticulation:enabledSelfCollisions``.
    """


@configclass
class NewtonArticulationCfg(ArticulationRootFragment):
    """``newton:*`` articulation-root attributes for Newton.

    A single-namespace fragment (see :class:`~isaaclab.sim.schemas.SchemaFragment`) carrying
    Newton-native self-collision control. It owns the ``NewtonArticulationRootAPI`` applied
    schema. Composes with :class:`~isaaclab_ov.sim.schemas.PhysxArticulationCfg` in an
    ``articulation_props`` fragment list; the ``UsdPhysics.ArticulationRootAPI`` anchor is
    applied by :func:`~isaaclab.sim.schemas.apply_articulation_root_properties`.

    .. note::
        If the values are None, they are not modified.
    """

    _usd_namespace: ClassVar[str | None] = "newton"
    _usd_applied_schema: ClassVar[str | None] = "NewtonArticulationRootAPI"

    self_collision_enabled: bool | None = None
    """Whether self-collisions between bodies in this articulation are enabled.

    Written to ``newton:selfCollisionEnabled`` via ``NewtonArticulationRootAPI``. Newton's
    resolver checks this native attribute first before falling back to the PhysX namespace
    (:attr:`~isaaclab_ov.sim.schemas.PhysxArticulationCfg.enabled_self_collisions`).
    """
