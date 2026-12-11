# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD schema authoring for Newton-native actuators.

:func:`define_actuator_properties` translates IsaacLab actuator configs
into ``NewtonActuator`` USD prims. Both the Newton ``ModelBuilder.add_usd``
path and the PhysX adapter's
:meth:`~isaaclab.actuators.newton.adapter.NewtonActuatorAdapter.from_usd`
read the same authored prims, ensuring both backends construct
:class:`~newton.actuators.Actuator` instances with matching parameters.

This module lives on the schema side so that authoring is a regular
``define_*_properties`` step in the spawner pipeline, alongside
:func:`define_articulation_root_properties` and friends, rather than a
side effect of asset construction.
"""

from __future__ import annotations

import json
import logging
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from operator import attrgetter
from typing import Any

import onnx
import torch

from pxr import Sdf, Usd, UsdPhysics

from ...actuators.actuator_bam_cfg import BAM_DRIVE_API, BAM_MODEL_FLAGS, BamActuatorCfg
from ...actuators.actuator_base import ActuatorBase
from ...actuators.actuator_base_cfg import ActuatorBaseCfg, _is_implicit_actuator_cfg
from ...actuators.actuator_net import ActuatorNetLSTM, ActuatorNetMLP
from ...actuators.actuator_net_cfg import ActuatorNetLSTMCfg, ActuatorNetMLPCfg
from ...actuators.actuator_pd import DCMotor, DelayedPDActuator, IdealPDActuator, RemotizedPDActuator
from ...actuators.actuator_pd_cfg import (
    DCMotorCfg,
    DelayedPDActuatorCfg,
    IdealPDActuatorCfg,
    RemotizedPDActuatorCfg,
)
from ...utils import validate
from ...utils.assets import retrieve_file_path
from ...utils.backend_utils import FactoryBase
from ...utils.string import (
    find_unique_string_name,
    resolve_matching_names,
    resolve_matching_names_values,
    string_to_callable,
    to_camel_case,
)
from ..simulation_context import SimulationContext
from ..utils.queries import find_matching_prims
from ..utils.stage import get_current_stage
from .schemas import drive_instance_name

logger = logging.getLogger(__name__)

_JOINT_TYPES = frozenset({"PhysicsRevoluteJoint", "PhysicsPrismaticJoint"})

_PD_API = "NewtonPDControlAPI"
_NEURAL_API = "NewtonNeuralControlAPI"
_MAX_EFFORT_API = "NewtonMaxEffortClampingAPI"
_DC_MOTOR_API = "NewtonEffortSpeedClampingAPI"
_POSITION_BASED_API = "NewtonPositionBasedClampingAPI"
_DELAY_API = "NewtonActuatorDelayAPI"

_DEPRECATED_APIS = {"NewtonDCMotorClampingAPI": _DC_MOTOR_API}
"""Deprecated schemas and their replacements; authoring swaps them and keeps their authored values."""

_FLOAT = Sdf.ValueTypeNames.Float
_INT = Sdf.ValueTypeNames.Int


def _resolve_actuator_class(class_type: type | str) -> type:
    """Resolve and validate an actuator class reference for authoring identity checks."""
    if isinstance(class_type, str):
        try:
            class_type = string_to_callable(str(class_type))
        except (AttributeError, ImportError, ValueError) as error:
            raise ValueError(f"Unable to resolve actuator class '{class_type}'.") from error
    if not isinstance(class_type, type) or not issubclass(class_type, ActuatorBase):
        raise ValueError(f"Actuator class must derive from ActuatorBase, got {class_type!r}.")
    return class_type


def _is_newton_native_actuator_cfg(cfg: ActuatorBaseCfg) -> bool:
    """Return whether an actuator config can be authored as a Newton actuator."""
    layout = _actuator_layout(cfg)
    if layout is None:
        return False
    if layout.actuator_class is None:
        return cfg.class_type is None
    try:
        return _resolve_actuator_class(cfg.class_type) is layout.actuator_class
    except ValueError:
        return False


def validate_newton_native_actuator_cfgs(actuator_cfgs: dict[str, ActuatorBaseCfg]) -> None:
    """Reject explicit actuator configurations that Newton cannot author."""
    from newton.actuators import ComponentKind, get_actuator_schemas  # noqa: PLC0415

    unsupported_groups = []
    explicit_cfgs = {}
    for group_name, cfg in actuator_cfgs.items():
        try:
            is_implicit = _is_implicit_actuator_cfg(cfg)
        except ValueError:
            is_implicit = False
        if is_implicit:
            continue
        if _is_newton_native_actuator_cfg(cfg):
            explicit_cfgs[group_name] = cfg
        else:
            unsupported_groups.append(f"'{group_name}' ({type(cfg).__name__})")
    if unsupported_groups:
        raise ValueError(
            "Newton-native actuator execution does not support "
            f"{', '.join(unsupported_groups)}. Disable 'use_newton_actuators' or use a supported actuator config."
        )
    drives, known = set(get_actuator_schemas(kind=ComponentKind.CONTROL)), set(get_actuator_schemas())
    for group_name, cfg in explicit_cfgs.items():
        layout = _actuator_layout(cfg)
        unregistered = ({layout.drive} - drives) | ({field.schema for field in layout.fields} - known)
        if unregistered:
            raise ValueError(
                f"Actuator group '{group_name}' ({type(cfg).__name__}) uses schemas {sorted(unregistered)} that are"
                " not registered with Newton. Register them with newton.actuators.register_actuator_component"
                " before spawning assets."
            )


def resolve_per_dof(
    value: dict[str, float | int] | float | int | None,
    joint_names: list[str],
    cast: type = float,
) -> dict[str, float | int]:
    """Expand scalar or regex-keyed actuator values into a sparse joint-name mapping.

    .. deprecated:: 3.1
        Use :func:`~isaaclab.utils.string.resolve_matching_names_values` for regex mappings.
        Handle None as an empty mapping and broadcast scalars directly.

    Args:
        value: Scalar, regex-keyed mapping, or None for no configured values.
        joint_names: Joint names against which patterns are resolved.
        cast: Conversion applied to each configured value. Defaults to float.

    Returns:
        Configured values keyed by matching joint name; None returns an empty mapping.

    Raises:
        ValueError: If a mapping pattern matches no joint, or a joint matches several patterns.
    """
    warnings.warn(
        "resolve_per_dof is deprecated. Use isaaclab.utils.string.resolve_matching_names_values for regex"
        " mappings, broadcast scalar values directly, and use an empty mapping for None.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _configured_values(value, joint_names, cast)


def define_actuator_properties(
    prim_path: str,
    actuator_cfgs: dict[str, ActuatorBaseCfg],
    stage: Usd.Stage | None = None,
) -> None:
    """Author ``NewtonActuator`` USD prims under an articulation root.

    Every joint covered by an explicit (non-implicit) Lab actuator config ends up with one
    active ``NewtonActuator`` prim. A config is authored onto the joint's USD actuator when
    its drive matches, so values the config leaves unset keep the asset's value; otherwise
    the USD actuators are replaced by a new prim. See :ref:`USD actuator overrides <actuators-usd-override>` for the
    rules and the schemas each config type authors. Joints **not** covered by any Lab
    config keep their USD-authored actuators unchanged.

    No-ops (returns immediately) when:

    * the active :class:`~isaaclab.sim.SimulationContext` was configured
      with ``use_newton_actuators=False`` and no BAM groups (or no context is active), or
    * *prim_path* does not resolve to a valid prim on the stage.

    Must be called **after** the articulation is spawned (joint prims
    exist on stage) and **before** the cloner / ``ModelBuilder.add_usd``
    reads the stage.

    Args:
        prim_path: Root prim path of the articulation (e.g.
            ``"/World/Env_0/Robot"``). May contain a regex pattern; every matching prim is
            authored, because a multi-asset spawner creates a distinct articulation per match.
        actuator_cfgs: Mapping of group name to
            :class:`~isaaclab.actuators.ActuatorBaseCfg`.
        stage: USD stage to author on. When ``None``, the current stage
            is used.

    Raises:
        ValueError: If BAM is configured without native Newton execution, or if Newton-native execution is
            enabled and an explicit actuator config is unsupported or invalid, a mapping pattern matches no
            joint or a joint matches several, or a component the config adds lacks a required value.
        TypeError: If a config that matches joints leaves a field at ``MISSING``.
    """
    sim_ctx = SimulationContext.instance()
    sim_cfg = sim_ctx.cfg if sim_ctx is not None else None
    if sim_cfg is not None and any(isinstance(cfg, BamActuatorCfg) for cfg in actuator_cfgs.values()):
        if not sim_cfg.use_newton_actuators or FactoryBase._get_backend() != "newton":
            raise ValueError("BAM requires use_newton_actuators=True with the Newton backend and MJWarp solver.")
    if sim_cfg is None or not sim_cfg.use_newton_actuators:
        return

    if stage is None:
        stage = get_current_stage()

    # Each match is a separately spawned articulation. A multi-asset spawner creates one per asset
    # before cloning, and the Newton builder only sees actuators authored on the prim it imports.
    for prim in find_matching_prims(prim_path, stage):
        author_actuator_prims(stage, str(prim.GetPath()), actuator_cfgs)


def author_actuator_prims(
    stage: Usd.Stage,
    articulation_prim_path: str,
    actuator_cfgs: dict[str, ActuatorBaseCfg],
) -> None:
    """Author the ``NewtonActuator`` prims of one articulation.

    Args:
        stage: USD stage to author on.
        articulation_prim_path: Root prim path of one articulation.
        actuator_cfgs: Mapping of group name to actuator config.

    Raises:
        ValueError: If the articulation prim is missing, a config is unsupported or invalid, a mapping pattern
            matches no joint or a joint matches several, or a component the config adds lacks a required value.
        TypeError: If a config that matches joints leaves a field at ``MISSING``.
    """
    art_prim = stage.GetPrimAtPath(articulation_prim_path)
    if not art_prim.IsValid():
        raise ValueError(f"Articulation prim not found: {articulation_prim_path}")

    validate_newton_native_actuator_cfgs(actuator_cfgs)

    joint_inventory = _collect_joint_prims(art_prim)
    all_joint_names = list(joint_inventory.keys())
    actuator_prims = _collect_actuator_prims(art_prim)

    for group_name, cfg in actuator_cfgs.items():
        if _is_implicit_actuator_cfg(cfg):
            continue

        _ids, joint_names = resolve_matching_names(cfg.joint_names_expr, all_joint_names)
        if not joint_names:
            continue

        validate(cfg)
        joints = {name: stage.GetPrimAtPath(joint_inventory[name]) for name in joint_names}
        _author_group(stage, articulation_prim_path, group_name, cfg, joints, actuator_prims)


"""
Private helpers.
"""


@dataclass(frozen=True)
class ActuatorField:
    """A ``NewtonActuator`` attribute that an actuator config can author."""

    name: str
    """Config field that sets the attribute, as a dotted path; also named in errors."""

    schema: str
    """API schema that owns the attribute."""

    attr: str
    """USD attribute name."""

    type_name: Sdf.ValueTypeName = _FLOAT
    """USD value type of the attribute."""

    source: Callable[[ActuatorBaseCfg, list[str]], dict[str, Any]] | None = None
    """Values the config sets, keyed by joint name; joints left out keep the USD value. Defaults to :attr:`name`."""

    default: float | Callable[[ActuatorBaseCfg, Usd.Prim, bool], float | None] | None = None
    """Value for a component the config adds and leaves unset, or a callable ``(cfg, joint_prim, new_prim)``."""

    required: bool = False
    """Whether a component the config adds needs the value; Newton validates the components a USD prim keeps."""

    def configured(self, cfg: ActuatorBaseCfg, joint_names: list[str]) -> dict[str, Any]:
        """Return the values *cfg* sets, keyed by joint name."""
        if self.source is not None:
            return self.source(cfg, joint_names)
        return _configured_values(attrgetter(self.name)(cfg), joint_names, int if self.type_name == _INT else float)


@dataclass(frozen=True)
class ActuatorLayout:
    """The ``NewtonActuator`` components and attributes of one actuator config type."""

    actuator_class: type[ActuatorBase] | None
    """Isaac Lab actuator class the config must name, or None when the config names none."""

    drive: str
    """Drive schema; an existing prim is authored onto only when it has this drive."""

    fields: tuple[ActuatorField, ...]
    """Attributes the config type can author; their schemas and the drive are all it keeps.

    For schemas without a USD definition, declare shared properties here so they
    remain protected when another component is removed.
    """

    def with_drive(self, drive: str) -> ActuatorLayout:
        """Return a layout with a different drive schema, preserving its fields and defaults.

        Fields owned by the old drive are retargeted to ``drive``. Fields of
        other components, including their fallback callbacks, remain unchanged.

        Args:
            drive: Newton-registered API schema of the replacement drive.

        Returns:
            Copy of this layout with the drive and its field schemas replaced.
        """
        return replace(
            self,
            drive=drive,
            fields=tuple(
                replace(field, schema=drive) if field.schema == self.drive else field for field in self.fields
            ),
        )


def _schema_property_names(schema: str) -> set[str] | None:
    """Return a component's USD properties, or None when their ownership is unknown."""
    definition = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema)
    if definition is not None:
        return set(definition.GetPropertyNames())
    # Stock layouts also describe their properties when their USD plugin is unavailable.
    names = {field.attr for layout in _ACTUATOR_LAYOUTS.values() for field in layout.fields if field.schema == schema}
    return names or None


def _author_group(
    stage: Usd.Stage,
    articulation_prim_path: str,
    group_name: str,
    cfg: ActuatorBaseCfg,
    joints: dict[str, Usd.Prim],
    actuator_prims: dict[str, list[Usd.Prim]],
) -> None:
    """Author the actuators of one group, raising before a joint's edits if a required value is missing.

    A value the config sets is authored. An unset value keeps the prim's opinion when the prim keeps
    that value's schema; otherwise it takes the field's default.
    """
    from newton.actuators import ComponentKind, get_actuator_schemas  # noqa: PLC0415

    layout = _actuator_layout(cfg)
    component_schemas = {schema for kind in ComponentKind for schema in get_actuator_schemas(kind=kind)}
    configured = {field.attr: field.configured(cfg, list(joints)) for field in layout.fields}
    allowed = {layout.drive, *(field.schema for field in layout.fields)}
    for joint_name, joint_prim in joints.items():
        existing = actuator_prims.get(str(joint_prim.GetPath()), [])
        prim, reason = _override_target(existing, layout.drive)
        applied = _applied_schemas(prim) if prim is not None else set()
        deprecated = applied & _DEPRECATED_APIS.keys()
        present = (applied - deprecated) | {_DEPRECATED_APIS[schema] for schema in deprecated}
        # A zero max_delay removes the delay component instead of authoring it.
        disabled = {_DELAY_API} if configured.get(_DELAY.attr, {}).get(joint_name) == 0 else set()
        dropped = sorted((present & component_schemas) - allowed)
        remove = sorted({*dropped, *(present & disabled)})
        unowned = [schema for schema in remove if _schema_property_names(schema) is None]
        if unowned:
            # Without a USD definition the component's properties cannot be told apart from the ones to keep.
            prim, reason = None, f"removing {unowned} in place needs their USD schema definitions"
            applied, present, deprecated, dropped, remove = set(), set(), set(), [], []
        removed_properties, kept_properties = set(), set()
        if remove:
            for schema in remove:
                removed_properties.update(_schema_property_names(schema))
            kept_properties = {field.attr for field in layout.fields if field.schema not in disabled}
            for schema in present - set(remove):
                kept_properties.update(_schema_property_names(schema) or ())
            definition = Usd.SchemaRegistry().FindConcretePrimDefinition(prim.GetTypeName())
            if definition is not None:
                kept_properties.update(definition.GetPropertyNames())
        values = []
        for field in layout.fields:
            value = configured[field.attr].get(joint_name)
            if field.schema in disabled or (value is None and field.schema in present):
                continue
            if value is None:
                default = field.default
                value = default(cfg, joint_prim, prim is None) if callable(default) else default
            if value is None:
                if field.required:
                    raise ValueError(
                        f"Actuator group '{group_name}' does not set '{field.name}' for joint '{joint_name}', and the"
                        f" joint has no USD actuator with {field.schema} to provide it."
                    )
                continue
            values.append((field, value))
        if reason is not None:
            logger.warning(
                f"Actuator group '{group_name}' replaces the USD actuators of joint '{joint_name}': {reason}. Values"
                " the configuration leaves unset use code defaults instead of the asset's."
            )
        if dropped:
            logger.warning(
                f"Actuator group '{group_name}' removes {dropped} from the USD actuator of joint '{joint_name}':"
                f" {type(cfg).__name__} does not model them."
            )
        if prim is None:
            # Define the new prim before deactivating the old ones, so a failure never leaves the joint without one.
            prim_path = find_unique_string_name(
                f"{articulation_prim_path}/{group_name}_{joint_name}_actuator",
                lambda path: not stage.GetPrimAtPath(path).IsValid(),
            )
            prim = stage.DefinePrim(prim_path, "NewtonActuator")
            prim.CreateRelationship("newton:targets").SetTargets([joint_prim.GetPath()])
            for old_prim in existing:
                old_prim.SetActive(False)
        for schema in sorted({*remove, *deprecated} & applied):
            prim.RemoveAppliedSchema(schema)
        for name in sorted(removed_properties - kept_properties):
            prop = prim.GetProperty(name)
            if isinstance(prop, Usd.Attribute) and prop.HasAuthoredValue():
                prop.Block()
            elif isinstance(prop, Usd.Relationship) and prop.HasAuthoredTargets():
                prop.SetTargets([])
        for schema in dict.fromkeys([layout.drive, *(f.schema for f, _ in values)]):
            if schema not in applied:
                prim.AddAppliedSchema(schema)
        for field, value in values:
            attr = prim.CreateAttribute(field.attr, field.type_name)
            # CreateAttribute keeps an existing type, including one authored on a weaker layer.
            if attr.GetTypeName() != field.type_name:
                attr.SetTypeName(field.type_name)
            attr.Set(value)
        if layout.drive == BAM_DRIVE_API:
            # Allocate the joint friction constraint; BAM overwrites this seed before each solve.
            joint_prim.CreateAttribute("newton:friction", _FLOAT).Set(1.0)


def _override_target(prims: list[Usd.Prim], drive: str) -> tuple[Usd.Prim | None, str | None]:
    """Choose the USD actuator prim a config with *drive* is authored onto.

    Returns:
        The prim, or None with the reason it must be replaced (None when the joint has no actuator).
    """
    from newton.actuators import ComponentKind, get_actuator_schemas  # noqa: PLC0415

    if not prims:
        return None, None
    if len(prims) > 1:
        return None, f"{len(prims)} actuator prims drive it"
    schemas = _applied_schemas(prims[0])
    drives = schemas & set(get_actuator_schemas(kind=ComponentKind.CONTROL))
    if drives != {drive}:
        return None, f"their drive {sorted(drives)} is not {drive}"
    unknown = schemas - set(get_actuator_schemas())
    if unknown:
        return None, f"they apply schemas {sorted(unknown)} the configuration cannot keep"
    return prims[0], None


def _applied_schemas(prim: Usd.Prim) -> set[str]:
    """Return the composed ``apiSchemas`` tokens of *prim*, including unregistered ones such as BAM's drive."""
    list_op = prim.GetMetadata("apiSchemas")
    return set(list_op.GetAddedOrExplicitItems()) if list_op is not None else set()


def _get_authored_joint_effort_limit(joint_prim: Usd.Prim) -> float | None:
    """Read a revolute or prismatic joint's authored USD drive effort limit."""
    drive_name = drive_instance_name(joint_prim)
    if drive_name is None:
        return None
    value = UsdPhysics.DriveAPI(joint_prim, drive_name).GetMaxForceAttr().Get()
    return None if value is None else float(value)


def _collect_joint_prims(art_prim: Usd.Prim) -> dict[str, str]:
    """Collect all joint prims under an articulation subtree.

    Returns:
        Ordered mapping of joint name to full prim path.
    """
    return {
        prim.GetName(): str(prim.GetPath()) for prim in Usd.PrimRange(art_prim) if prim.GetTypeName() in _JOINT_TYPES
    }


def _collect_actuator_prims(art_prim: Usd.Prim) -> dict[str, list[Usd.Prim]]:
    """Map joint paths to the active ``NewtonActuator`` prims under *art_prim* that drive them."""
    actuator_prims: dict[str, list[Usd.Prim]] = {}
    # Like ModelBuilder.add_usd: skip inactive and instanced prims, and use only the first target.
    for prim in Usd.PrimRange(art_prim):
        rel = prim.GetRelationship("newton:targets") if prim.GetTypeName() == "NewtonActuator" else None
        targets = rel.GetTargets() if rel else []
        if targets:
            actuator_prims.setdefault(str(targets[0]), []).append(prim)
    return actuator_prims


def _configured_values(value: Any, joint_names: list[str], cast: type = float) -> dict[str, Any]:
    """Return the values a scalar or regex-keyed mapping sets, keyed by the joints it matches."""
    if value is None:
        return {}
    if isinstance(value, dict):
        _, names, values = resolve_matching_names_values(value, joint_names)
        return {name: cast(v) for name, v in zip(names, values, strict=True)}
    return dict.fromkeys(joint_names, cast(value))


def _default_effort_limit(cfg: ActuatorBaseCfg, joint_prim: Usd.Prim, new_prim: bool) -> float | None:
    """Return the limit of an effort clamp the config adds for a joint it does not set.

    On a new prim, a configured mapping resolves unmatched joints to zero, like the Isaac Lab actuator models.
    Otherwise the joint's authored USD drive limit applies.
    """
    if new_prim and cfg.actuator_effort_limit is not None:
        return 0.0
    return _get_authored_joint_effort_limit(joint_prim)


def _exported_model_path(cfg: ActuatorNetMLPCfg | ActuatorNetLSTMCfg, joint_names: list[str]) -> dict[str, Any]:
    """Return a configured neural checkpoint for every joint, or no overrides when the checkpoint is unset."""
    if cfg.network_file is None:
        return {}
    meta: dict[str, Any] = {}
    if isinstance(cfg, ActuatorNetMLPCfg):
        indices = list(cfg.input_idx)
        # Newton takes non-negative history indices; a negative one counts back from the oldest sample, as Isaac Lab's
        # actuator reads it
        history_length = max(indices) + 1
        if min(indices) < -history_length:
            raise IndexError(f"MLP actuator history indices must be at least {-history_length}.")
        meta["model_type"] = "mlp"
        meta["input_order"] = cfg.input_order
        meta["input_idx"] = [index % history_length for index in indices]
        meta["pos_scale"] = cfg.pos_scale
        meta["vel_scale"] = cfg.vel_scale
        # Newton reads effort_scale before its torque_scale alias, so a file's effort_scale cannot shadow the config
        meta["effort_scale"] = cfg.torque_scale
    else:
        meta["model_type"] = "lstm"
    return dict.fromkeys(joint_names, Sdf.AssetPath(resave_checkpoint_with_metadata(cfg.network_file, meta)))


def _bam_value(
    name: str, type_name: Sdf.ValueTypeName = _FLOAT, default: float | None = None, required: bool = False
) -> ActuatorField:
    """Return the BAM drive attribute set by a :class:`BamActuatorCfg` field, named after its DriveBam argument."""
    attr = f"newton:{to_camel_case(name.removeprefix('motor.'))}"
    return ActuatorField(name, BAM_DRIVE_API, attr, type_name, default=default, required=required)


def _bam_model_flag(flag: str) -> ActuatorField:
    """Return a BAM drive flag set by the friction model of the :class:`BamMotorCfg`."""

    def source(cfg: BamActuatorCfg, joint_names: list[str]) -> dict[str, int]:
        model = cfg.motor.model
        return _configured_values(BAM_MODEL_FLAGS[model][flag] if model is not None else None, joint_names, int)

    return ActuatorField("motor.model", BAM_DRIVE_API, f"newton:{to_camel_case(flag)}", _INT, source, required=True)


def _bam_effort_limits(cfg: BamActuatorCfg, joint_names: list[str]) -> dict[str, float]:
    """Return the configured BAM effort limit, defaulting to the stall torque at the highest sampled voltage."""
    if cfg.actuator_effort_limit is not None:
        return _configured_values(cfg.actuator_effort_limit, joint_names)
    voltage = max(cfg.vin_range) if cfg.vin_range is not None else cfg.vin
    if cfg.motor.kt is None or cfg.motor.resistance is None or voltage is None:
        if any(v is not None for v in (voltage, cfg.motor.kt, cfg.motor.resistance)):
            logger.warning(
                f"The BAM configuration of joints {joint_names} changes only part of the stall torque inputs, so their"
                " limit stays the USD actuator's authored one or, without it, the drive's vin * kt / resistance"
                " default, which ignores vin_range. Set actuator_effort_limit to choose it."
            )
        return {}
    return dict.fromkeys(joint_names, voltage * cfg.motor.kt / cfg.motor.resistance)


_PD_GAINS = (
    ActuatorField("stiffness", _PD_API, "newton:kp", default=0.0),
    ActuatorField("damping", _PD_API, "newton:kd", default=0.0),
)
_MAX_EFFORT = ActuatorField("actuator_effort_limit", _MAX_EFFORT_API, "newton:maxEffort", default=_default_effort_limit)
_DC_MOTOR = (
    ActuatorField("saturation_effort", _DC_MOTOR_API, "newton:saturationEffort", required=True),
    ActuatorField("actuator_velocity_limit", _DC_MOTOR_API, "newton:velocityLimit"),
    ActuatorField("actuator_effort_limit", _DC_MOTOR_API, "newton:maxMotorEffort", default=_default_effort_limit),
)
_DELAY = ActuatorField("max_delay", _DELAY_API, "newton:delaySteps", _INT)
_POSITION_BASED = tuple(
    ActuatorField(
        "joint_parameter_lookup",
        _POSITION_BASED_API,
        attr,
        Sdf.ValueTypeNames.FloatArray,
        lambda cfg, names, column=column: (
            {}
            if cfg.joint_parameter_lookup is None
            else dict.fromkeys(names, [float(r[column]) for r in cfg.joint_parameter_lookup])
        ),
        required=True,
    )
    for attr, column in (("newton:lookupPositions", 0), ("newton:lookupEfforts", 2))
)
_NEURAL_MODEL = ActuatorField(
    "network_file", _NEURAL_API, "newton:modelPath", Sdf.ValueTypeNames.Asset, _exported_model_path, required=True
)

# A new prim requires the fit and supply: the drive would silently fall back to m1 friction and no current limit.
_BAM_FIELDS = (
    *(_bam_value(f"motor.{name}", required=True) for name in ("kt", "resistance", "error_gain")),
    *(_bam_value(f"motor.{name}", required=True) for name in ("max_current", "friction_base")),
    *(_bam_value(f"motor.{name}", default=1.0) for name in ("max_pwm", "dtheta_stribeck", "alpha")),
    *(
        _bam_value(f"motor.{name}", default=0.0)
        for name in (
            "friction_stribeck",
            "load_friction_motor",
            "load_friction_external",
            "load_friction_motor_stribeck",
            "load_friction_external_stribeck",
            "load_friction_motor_quad",
            "load_friction_external_quad",
        )
    ),
    *(_bam_model_flag(flag) for flag in ("stribeck", "load_dependent", "quadratic")),
    *(_bam_value(name, required=True) for name in ("kp_fw", "vin")),
    *(_bam_value(name) for name in ("vin_min", "delay_hold_prob")),
    *(_bam_value(name, _INT) for name in ("min_delay", "max_delay", "delay_update_period")),
    # Flag backlash drives so they never merge with regular ones; without a hinge template, keep the USD flag.
    ActuatorField(
        "backlash_joint_template",
        BAM_DRIVE_API,
        "newton:hasBacklash",
        _INT,
        lambda cfg, names: dict.fromkeys(names, 1) if cfg.backlash_joint_template is not None else {},
    ),
    # A new prim requires kt, resistance and vin, so the default only fills joints a configured mapping skips.
    ActuatorField(
        "actuator_effort_limit", BAM_DRIVE_API, "newton:maxEffort", _FLOAT, _bam_effort_limits, _default_effort_limit
    ),
)

_ACTUATOR_LAYOUTS: dict[type, ActuatorLayout] = {
    IdealPDActuatorCfg: ActuatorLayout(IdealPDActuator, _PD_API, (*_PD_GAINS, _MAX_EFFORT)),
    DelayedPDActuatorCfg: ActuatorLayout(DelayedPDActuator, _PD_API, (*_PD_GAINS, _MAX_EFFORT, _DELAY)),
    RemotizedPDActuatorCfg: ActuatorLayout(RemotizedPDActuator, _PD_API, (*_PD_GAINS, *_POSITION_BASED, _DELAY)),
    DCMotorCfg: ActuatorLayout(DCMotor, _PD_API, (*_PD_GAINS, *_DC_MOTOR)),
    ActuatorNetMLPCfg: ActuatorLayout(ActuatorNetMLP, _NEURAL_API, (_NEURAL_MODEL, *_DC_MOTOR)),
    ActuatorNetLSTMCfg: ActuatorLayout(ActuatorNetLSTM, _NEURAL_API, (_NEURAL_MODEL, *_DC_MOTOR)),
    BamActuatorCfg: ActuatorLayout(None, BAM_DRIVE_API, _BAM_FIELDS),
}
"""Newton actuator layout of each supported config type; subclasses use their closest base's layout."""


def _actuator_layout(cfg: ActuatorBaseCfg) -> ActuatorLayout | None:
    """Return the Newton actuator layout of *cfg*'s type, or None if Newton cannot author it."""
    layout = cfg.get_native_actuator_layout()
    if layout is not None and not isinstance(layout, ActuatorLayout):
        raise TypeError("get_native_actuator_layout() must return an ActuatorLayout or None.")
    return layout


def _builtin_actuator_layout(cfg: ActuatorBaseCfg) -> ActuatorLayout | None:
    """Return the closest stock layout without calling the config's override."""
    return next((_ACTUATOR_LAYOUTS[cls] for cls in type(cfg).__mro__ if cls in _ACTUATOR_LAYOUTS), None)


def resave_checkpoint_with_metadata(original_path: str, metadata: dict[str, Any]) -> str:
    """Re-save a neural-network checkpoint with updated metadata.

    Newton's neural drives take their settings only from the checkpoint's metadata (the USD actuator gives the path),
    so this writes the config's settings there. Resolves the configured path through the shared asset cache and merges
    *metadata* into the checkpoint's metadata (Lab config values take precedence). An ONNX model keeps its network:
    Newton runs it with Warp-NN inside its CUDA graph, so it must follow Newton's neural-drive ONNX layout; when it
    already holds the merged metadata, Newton reads the cached file itself. A TorchScript checkpoint is exported in
    Newton's ``.pt2`` format with a dynamic batch dimension, which Newton runs outside its graph. A temporary file
    persists for the lifetime of the process.

    Args:
        original_path: Path or URL of an ONNX model or a TorchScript actuator checkpoint.
        metadata: Overrides for the checkpoint's metadata. The merged metadata must include
            ``model_type`` (``"mlp"`` or ``"lstm"``) and, for MLP models, ``input_idx``.

    Returns:
        Path to the temporary ``.onnx`` or ``.pt2`` checkpoint, or to the cached ONNX model when its metadata is
        unchanged.
    """
    local_path = retrieve_file_path(original_path)
    if local_path.endswith(".onnx"):
        model = onnx.load(local_path)
        properties = [(prop.key, prop.value) for prop in model.metadata_props]
        _write_onnx_metadata(model, {**_read_onnx_metadata(model), **metadata})
        if [(prop.key, prop.value) for prop in model.metadata_props] == properties:
            return local_path
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
            onnx.save(model, tmp.name)
        return tmp.name

    # Deferred: importing the converter loads torch._dynamo, which adds seconds to every articulation spawn.
    from torch._export.converter import TS2EPConverter  # noqa: PLC0415

    extra_files: dict[str, str] = {"metadata.json": ""}
    try:
        net = torch.jit.load(local_path, map_location="cpu", _extra_files=extra_files)
        existing_meta = json.loads(extra_files["metadata.json"]) if extra_files["metadata.json"] else {}
    except Exception as exc:
        raise ValueError(
            f"Cannot load checkpoint at '{original_path}'; expected a TorchScript archive, or an ONNX model named"
            " .onnx."
        ) from exc

    merged = {**existing_meta, **metadata}
    batch = torch.export.Dim("batch")
    if merged["model_type"] == "lstm":
        weights = net.lstm.state_dict()
        merged["num_layers"] = len(weights) // 4
        merged["hidden_size"] = weights["weight_hh_l0"].shape[1]
        state_shape = (merged["num_layers"], 3, merged["hidden_size"])
        inputs = (torch.zeros(3, 1, 2), (torch.zeros(state_shape), torch.zeros(state_shape)))
        dynamic_shapes = ({0: batch}, ({1: batch}, {1: batch}))
    else:
        inputs = (torch.zeros(3, 2 * len(merged["input_idx"])),)
        dynamic_shapes = ({0: batch},)

    converter = TS2EPConverter(net.eval(), inputs)
    # Fold TorchScript's rank checks before converting LSTM control flow.
    torch._C._jit_pass_peephole(converter.ts_graph, False)
    torch._C._jit_pass_constant_propagation(converter.ts_graph)
    program = converter.convert()
    graph = program.module(check_guards=False)
    # Lifted LSTM weights must move with the module when Newton selects its device.
    for name, tensor in program.constants.items():
        if isinstance(tensor, torch.Tensor):
            delattr(graph, name)
            graph.register_buffer(name, tensor)
    # The converter specializes LSTM batches; export the graph with an explicit batch contract.
    program = torch.export.export(graph, inputs, dynamic_shapes=dynamic_shapes)

    with tempfile.NamedTemporaryFile(suffix=".pt2", delete=False) as tmp:
        tmp_path = tmp.name
    extra_out = {"metadata.json": json.dumps(merged)}
    torch.export.save(program, tmp_path, extra_files=extra_out)

    return tmp_path


def _read_onnx_metadata(model: onnx.ModelProto) -> dict[str, Any]:
    """Read an ONNX model's metadata as Newton does: one JSON ``metadata`` property, else one entry per property.

    Raises:
        ValueError: If the ``metadata`` property is not a JSON object.
    """
    properties = {prop.key: prop.value for prop in model.metadata_props}
    if "metadata" in properties:
        try:
            metadata = json.loads(properties["metadata"])
        except json.JSONDecodeError as error:
            raise ValueError("The ONNX metadata property 'metadata' is not valid JSON.") from error
        if not isinstance(metadata, dict):
            raise ValueError(f"The ONNX metadata property 'metadata' holds a {type(metadata).__name__}, not an object.")
        return metadata
    metadata = {}
    for key, value in properties.items():
        try:
            metadata[key] = json.loads(value)
        except json.JSONDecodeError:
            metadata[key] = value
    return metadata


def _write_onnx_metadata(model: onnx.ModelProto, metadata: dict[str, Any]) -> None:
    """Store metadata as one JSON object in the model's ``metadata`` property, keeping its other properties."""
    prop = next((prop for prop in model.metadata_props if prop.key == "metadata"), None)
    (prop or model.metadata_props.add(key="metadata")).value = json.dumps(metadata)
