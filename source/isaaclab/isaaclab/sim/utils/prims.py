# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for creating and manipulating USD prims."""

from __future__ import annotations

import functools
import inspect
import logging
import math
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ParamSpec, overload

import torch

from ...utils import to_dict
from ...utils.assets import retrieve_file_path
from ...utils.string import to_camel_case
from .queries import (
    find_matching_prim_paths,
    has_deformable_body_api,
    has_deformable_curve_api,
    path_expr_to_glob,
    split_path_expr,
)
from .semantics import add_labels
from .stage import get_current_stage, resolve_paths
from .transforms import convert_world_pose_to_local, standardize_xform_ops

if TYPE_CHECKING:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils  # noqa: F401

    from ..spawners.spawner_cfg import SpawnerCfg

logger = logging.getLogger(__name__)


"""
General Utils
"""


def create_prim(
    prim_path: str,
    prim_type: str = "Xform",
    position: Any | None = None,
    translation: Any | None = None,
    orientation: Any | None = None,
    scale: Any | None = None,
    usd_path: str | None = None,
    semantic_label: str | None = None,
    semantic_type: str = "class",
    attributes: dict | None = None,
    stage: Usd.Stage | None = None,
    variants: object | dict[str, str] | None = None,
) -> Usd.Prim:
    """Creates a prim in the provided USD stage.

    The method applies the specified transforms, the semantic label and sets the specified attributes.
    The transform can be specified either in world space (using ``position``) or local space (using
    ``translation``).

    The function determines the coordinate system of the transform based on the provided arguments.

    * If ``position`` is provided, it is assumed the orientation is provided in the world frame as well.
    * If ``translation`` is provided, it is assumed the orientation is provided in the local frame as well.

    The scale is always applied in the local frame.

    A referenced file in other units is converted to the stage's units by :func:`add_usd_reference`. The
    transform given here is in the stage's units, and a given ``scale`` applies on top of the conversion.

    The function handles various sequence types (list, tuple, numpy array, torch tensor)
    and converts them to properly-typed tuples for operations on the prim.

    .. note::
        Transform operations are standardized to the USD convention: translate, orient (quaternion),
        and scale, in that order. See :func:`standardize_xform_ops` for more details.

    Args:
        prim_path:
            The path of the new prim.
        prim_type:
            Prim type name. Defaults to "Xform", in which case a simple Xform prim is created.
        position:
            Prim position in world space as (x, y, z). If the prim has a parent, this is
            automatically converted to local space relative to the parent. Cannot be used with
            ``translation``. Defaults to None, in which case no position is applied.
        translation:
            Prim translation in local space as (x, y, z). This is applied directly without
            any coordinate transformation. Cannot be used with ``position``. Defaults to None,
            in which case no translation is applied.
        orientation:
            Prim rotation as a quaternion (x, y, z, w). When used with ``position``, the
            orientation is also converted from world space to local space. When used with ``translation``,
            it is applied directly as local orientation. Defaults to None.
        scale:
            Scaling factor in x, y, z. Applied in local space. Defaults to None,
            in which case the referenced asset's scale is preserved.
        usd_path:
            Path to the USD file that this prim will reference. Defaults to None.
        semantic_label:
            Semantic label to apply to the prim. Defaults to None, in which case no label is added.
        semantic_type:
            Semantic type for the label. Defaults to "class".
        attributes:
            Key-value pairs of prim attributes to set. Defaults to None, in which case no attributes are set.
        stage:
            The stage to create the prim in. Defaults to None, in which case the current stage is used.
        variants:
            Variant selections on the referenced asset, made before its units are converted. Defaults to None.

    Returns:
        The created USD prim.

    Raises:
        ValueError: If there is already a prim at the provided prim path.
        ValueError: If both position and translation are provided.

    Example:
        >>> import isaaclab.sim as sim_utils
        >>>
        >>> # Create a cube at world position (1.0, 0.5, 0.0)
        >>> sim_utils.create_prim(
        ...     prim_path="/World/Parent/Cube",
        ...     prim_type="Cube",
        ...     position=(1.0, 0.5, 0.0),
        ...     attributes={"size": 2.0},
        ... )
        Usd.Prim(</World/Parent/Cube>)
        >>>
        >>> # Create a sphere with local translation relative to its parent
        >>> sim_utils.create_prim(
        ...     prim_path="/World/Parent/Sphere",
        ...     prim_type="Sphere",
        ...     translation=(0.5, 0.0, 0.0),
        ...     scale=(2.0, 2.0, 2.0),
        ... )
        Usd.Prim(</World/Parent/Sphere>)
    """
    from pxr import UsdGeom  # noqa: PLC0415

    if position is not None and translation is not None:
        raise ValueError("Cannot provide both position and translation. Please provide only one.")

    stage = get_current_stage() if stage is None else stage
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")

    if usd_path is None:
        prim = stage.DefinePrim(prim_path, prim_type)
    else:
        prim = add_usd_reference(prim_path, usd_path, prim_type, stage, variants)
    if not prim.IsValid():
        raise ValueError(f"Failed to create prim at path: '{prim_path}' of type: '{prim_type}'.")
    if attributes is not None:
        for k, v in attributes.items():
            prim.GetAttribute(k).Set(v)
    if semantic_label is not None:
        add_labels(prim, labels=[semantic_label], instance_name=semantic_type)

    if not prim.IsA(UsdGeom.Xformable):
        logger.debug(
            f"Prim at path '{prim.GetPath().pathString}' is of type '{prim.GetTypeName()}', "
            "which is not an Xformable. Transform operations will not be standardized. "
            "This is expected for material, shader, and scope prims."
        )
        return prim

    position = _to_tuple(position) if position is not None else None
    translation = _to_tuple(translation) if translation is not None else None
    orientation = _to_tuple(orientation) if orientation is not None else None
    scale = _to_tuple(scale) if scale is not None else None
    # a world-frame pose is expressed relative to the parent before authoring
    if position is not None:
        translation, orientation = convert_world_pose_to_local(position, orientation, ref_prim=prim.GetParent())
    standardize_xform_ops(prim, translation, orientation, scale)
    return prim


def delete_prim(prim_path: str | Sequence[str], stage: Usd.Stage | None = None) -> bool:
    """Removes the USD Prim and its descendants from the scene if able.

    Args:
        prim_path: The path of the prim to delete. If a list of paths is provided,
            the function will delete all the prims in the list.
        stage: The stage to delete the prim in. Defaults to None, in which case the current stage is used.

    Returns:
        True if the prim or prims were deleted successfully, False otherwise.

    Example:
        >>> import isaaclab.sim as sim_utils
        >>>
        >>> sim_utils.delete_prim("/World/Cube")
    """
    from pxr import UsdUtils  # noqa: PLC0415

    # convert prim_path to list if it is a string
    if isinstance(prim_path, str):
        prim_path = [prim_path]
    stage = get_current_stage() if stage is None else stage
    # FIXME: We should not need to cache the stage here. It should
    # happen at the creation of the stage.
    # the prim command looks for the stage ID in the stage cache
    # so we need to ensure the stage is cached
    stage_cache = UsdUtils.StageCache.Get()
    stage_id = stage_cache.GetId(stage).ToLongInt()
    if stage_id < 0:
        stage_id = stage_cache.Insert(stage).ToLongInt()

    # delete prims via the Sdf API directly
    success = True
    for path in prim_path:
        if not stage.RemovePrim(path):
            success = False
    return success


"""
USD Prim properties and attributes.
"""


def make_uninstanceable(prim_path: str | Sdf.Path, stage: Usd.Stage | None = None):
    """Check if a prim and its descendants are instanced and make them uninstanceable.

    This function checks if the prim at the specified prim path and its descendants are instanced.
    If so, it makes the respective prim uninstanceable by disabling instancing on the prim.

    This is useful when we want to modify the properties of a prim that is instanced. For example, if we
    want to apply a different material on an instanced prim, we need to make the prim uninstanceable first.

    Args:
        prim_path: The prim path to check.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
    """
    from pxr import Usd  # noqa: PLC0415

    # get stage handle
    if stage is None:
        stage = get_current_stage()

    # make paths str type if they aren't already
    prim_path = str(prim_path)
    # check if prim path is global
    if not prim_path.startswith("/"):
        raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
    # get prim
    prim = stage.GetPrimAtPath(prim_path)
    # check if prim is valid
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")
    # iterate over all prims under prim-path
    all_prims = [prim]
    while len(all_prims) > 0:
        # get current prim
        child_prim = all_prims.pop(0)
        # check if prim is instanced
        if child_prim.IsInstance():
            # make the prim uninstanceable
            child_prim.SetInstanceable(False)
        # add children to list
        all_prims += child_prim.GetFilteredChildren(Usd.TraverseInstanceProxies())


def make_ancestors_uninstanceable(prim_path: str | Sdf.Path, stage: Usd.Stage | None = None) -> None:
    """Disable instancing on every instance that encloses a prim, so the prim is no longer an instance proxy.

    This is the upward counterpart of :func:`make_uninstanceable`, which disables instancing on a prim and its
    descendants. Here only the enclosing instances change, outermost first, and the opinions are authored in the
    stage's current edit target.

    Args:
        prim_path: The prim path to make editable.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Raises:
        ValueError: If the prim path is not valid.
        RuntimeError: If a stronger opinion keeps an enclosing instance instanceable.
    """
    from pxr import Sdf  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()
    prim_path = Sdf.Path(str(prim_path))
    if not stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")
    for prefix in prim_path.GetPrefixes()[:-1]:
        ancestor = stage.GetPrimAtPath(prefix)
        if ancestor.IsInstance():
            ancestor.SetInstanceable(False)
            if ancestor.IsInstance():
                raise RuntimeError(f"Stronger source opinion keeps '{prefix}' instanceable.")


def move_rigid_body_to_root(prim_path: str | Sdf.Path, stage: Usd.Stage | None = None) -> None:
    """Move the single rigid body below a prim onto the prim itself.

    Asset files often nest their rigid body under a file-specific path, such as ``/Root/Geometry/<name>``.
    Heterogeneous cloning resolves the body path from one asset and applies it to every environment, so
    files whose body paths differ cannot share one physics view. Moving the body onto the spawned prim
    gives every file the same body path. The rigid-body schemas and their authored values move with it,
    and so does a mass schema authored on the body itself. Colliders and their mass properties stay
    where they are.

    When the body is offset from the prim, the prim's frame becomes the body frame: the geometry keeps its
    place, the body pose is read at the prim, and a center of mass or principal axes authored on the moved
    mass schema are re-expressed in the prim's frame.

    The function does nothing if the prim already is the rigid body.

    Args:
        prim_path: The path of the spawned prim.
        stage: The stage where the prim exists. Defaults to None, in which case the current stage is used.

    Raises:
        ValueError: If the prim path is not global (i.e: does not start with '/').
        ValueError: If the prim does not hold exactly one rigid body, if the body is inside an instance, or if a
            collider below the prim is outside the body.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()
    prim_path = str(prim_path)
    if not prim_path.startswith("/"):
        raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")

    prims = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if bodies == [prim]:
        return
    if len(bodies) != 1:
        raise ValueError(f"Expected one rigid body at or below '{prim_path}', found {len(bodies)}.")
    body = bodies[0]
    if body.IsInstanceProxy():
        raise ValueError(f"Rigid body '{body.GetPath()}' is inside an instance. Make the prim uninstanceable first.")
    # a collider outside the body has no body above it and is static; below the moved body it would join the body
    static = [
        str(p.GetPath())
        for p in prims
        if p.HasAPI(UsdPhysics.CollisionAPI) and not p.GetPath().HasPrefix(body.GetPath())
    ]
    if static:
        raise ValueError(f"Colliders {static} are outside the rigid body '{body.GetPath()}' and would join it.")
    # the prim's frame becomes the body frame; values authored in the old body frame are re-expressed in it
    offset, _ = UsdGeom.XformCache().ComputeRelativeTransform(body, prim)
    rotation = Gf.Quatf(Gf.Transform(offset).GetRotation().GetQuat())
    to_prim_frame = {
        "physics:centerOfMass": lambda com: Gf.Vec3f(offset.Transform(Gf.Vec3d(com))) if math.isfinite(com[0]) else com,
        "physics:principalAxes": lambda axes: rotation * axes,
    }

    applied = body.GetAppliedSchemas()
    moved = [schema for schema in ("PhysicsRigidBodyAPI", "PhysxRigidBodyAPI", "PhysicsMassAPI") if schema in applied]
    # a mass schema on a collider describes that collider, so it stays with the collider
    if body.HasAPI(UsdPhysics.CollisionAPI) and "PhysicsMassAPI" in moved:
        moved.remove("PhysicsMassAPI")
    # the PhysX schema is registered only with Kit, so its properties are matched by their namespace
    definitions = [Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(schema) for schema in moved]
    names = {name for definition in definitions if definition for name in definition.GetPropertyNames()}
    for prop in body.GetAuthoredProperties():
        name = prop.GetName()
        if name not in names and not name.startswith("physxRigidBody:"):
            continue
        if isinstance(prop, Usd.Relationship):
            prim.CreateRelationship(name).SetTargets(prop.GetTargets())
        else:
            value = prop.Get()
            prim.CreateAttribute(name, prop.GetTypeName()).Set(to_prim_frame.get(name, lambda v: v)(value))
    for schema in moved:
        prim.AddAppliedSchema(schema)
        body.RemoveAppliedSchema(schema)


def set_prim_visibility(prim: Usd.Prim, visible: bool) -> None:
    """Sets the visibility of the prim in the opened stage.

    .. note::

        The method does this through the USD API.

    Args:
        prim: the USD prim
        visible: flag to set the visibility of the usd prim in stage.

    Example:
        >>> import isaaclab.sim as sim_utils
        >>>
        >>> # given the stage: /World/Cube. Make the Cube not visible
        >>> prim = sim_utils.get_prim_at_path("/World/Cube")
        >>> sim_utils.set_prim_visibility(prim, False)
    """
    from pxr import UsdGeom  # noqa: PLC0415

    imageable = UsdGeom.Imageable(prim)
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()


def safe_set_attribute_on_usd_schema(schema_api: Usd.APISchemaBase, name: str, value: Any, camel_case: bool):
    """Set the value of an attribute on its USD schema if it exists.

    A USD API schema serves as an interface or API for authoring and extracting a set of attributes.
    They typically derive from the :class:`pxr.Usd.SchemaBase` class. This function checks if the
    attribute exists on the schema and sets the value of the attribute if it exists.

    Args:
        schema_api: The USD schema to set the attribute on.
        name: The name of the attribute.
        value: The value to set the attribute to.
        camel_case: Whether to convert the attribute name to camel case.

    Raises:
        TypeError: When the input attribute name does not exist on the provided schema API.
    """
    if value is None:
        return
    if camel_case:
        attr_name = to_camel_case(name, to="CC")
    else:
        attr_name = name
    # retrieve the attribute
    # reference: https://openusd.org/dev/api/_usd__page__common_idioms.html#Usd_Create_Or_Get_Property
    attr = getattr(schema_api, f"Create{attr_name}Attr", None)
    # check if attribute exists
    if attr is not None:
        attr().Set(value)
    else:
        # think: do we ever need to create the attribute if it doesn't exist?
        #   currently, we are not doing this since the schemas are already created with some defaults.
        logger.error(f"Attribute '{attr_name}' does not exist on prim '{schema_api.GetPath()}'.")
        raise TypeError(f"Attribute '{attr_name}' does not exist on prim '{schema_api.GetPath()}'.")


def safe_set_attribute_on_usd_prim(prim: Usd.Prim, attr_name: str, value: Any, camel_case: bool):
    """Set the value of a attribute on its USD prim.

    The function creates a new attribute if it does not exist on the prim. This is because in some cases (such
    as with shaders), their attributes are not exposed as USD prim properties that can be altered. This function
    allows us to set the value of the attributes in these cases.

    Args:
        prim: The USD prim to set the attribute on.
        attr_name: The name of the attribute.
        value: The value to set the attribute to.
        camel_case: Whether to convert the attribute name to camel case.
    """
    from pxr import Sdf  # noqa: PLC0415

    if value is None:
        return
    if camel_case:
        attr_name = to_camel_case(attr_name, to="cC")
    if isinstance(value, bool):
        sdf_type = Sdf.ValueTypeNames.Bool
    elif isinstance(value, int):
        sdf_type = Sdf.ValueTypeNames.Int
    elif isinstance(value, float):
        sdf_type = Sdf.ValueTypeNames.Float
    elif isinstance(value, str):
        sdf_type = Sdf.ValueTypeNames.String
    elif isinstance(value, (tuple, list)) and len(value) == 3 and any(isinstance(v, float) for v in value):
        sdf_type = Sdf.ValueTypeNames.Float3
    elif isinstance(value, (tuple, list)) and len(value) == 2 and any(isinstance(v, float) for v in value):
        sdf_type = Sdf.ValueTypeNames.Float2
    else:
        raise NotImplementedError(
            f"Cannot set attribute '{attr_name}' with value '{value}'. Please modify the code to support this type."
        )

    change_prim_property(
        prop_path=f"{prim.GetPath()}.{attr_name}",
        value=value,
        stage=prim.GetStage(),
        type_to_create_if_not_exist=sdf_type,
    )


def change_prim_property(
    prop_path: str | Sdf.Path,
    value: Any,
    stage: Usd.Stage | None = None,
    type_to_create_if_not_exist: Sdf.ValueTypeNames | None = None,
    is_custom: bool = False,
) -> bool:
    """Change or create a property value on a USD prim.

    This is a simplified property setter that works with the current edit target. If you need
    complex layer management, use :class:`omni.kit.commands.ChangePropertyCommand` instead.

    By default, this function changes the value of the property when it exists. If the property
    doesn't exist, :attr:`type_to_create_if_not_exist` must be provided to create it.

    Note:
        The attribute :attr:`value` must be the correct type for the property.
        For example, if the property is a float, the value must be a float.
        If it is supposed to be a RGB color, the value must be of type :class:`Gf.Vec3f`.

    Args:
        prop_path: Property path in the format ``/World/Prim.propertyName``.
        value: Value to set. If None, the attribute value goes to its default value.
            If the attribute has no default value, it is a silent no-op.
        stage: The USD stage. Defaults to None, in which case the current stage is used.
        type_to_create_if_not_exist: If not None and property doesn't exist, a new property will
            be created with the given type and value. Defaults to None.
        is_custom: If the property is created, specify if it is a custom property (not part of
            the schema). Defaults to False.

    Returns:
        True if the property was successfully changed, False otherwise.

    Raises:
        ValueError: If the prim does not exist at the specified path.

    Example:
        >>> import isaaclab.sim as sim_utils
        >>> from pxr import Sdf
        >>>
        >>> # Change an existing property
        >>> sim_utils.change_prim_property(prop_path="/World/Cube.size", value=2.0)
        True
        >>>
        >>> # Create a new custom property
        >>> sim_utils.change_prim_property(
        ...     prop_path="/World/Cube.customValue",
        ...     value=42,
        ...     type_to_create_if_not_exist=Sdf.ValueTypeNames.Int,
        ...     is_custom=True,
        ... )
        True
    """
    from pxr import Sdf, Usd  # noqa: PLC0415

    stage = get_current_stage() if stage is None else stage
    prop_path = Sdf.Path(prop_path)

    prim_path = prop_path.GetAbsoluteRootOrPrimPath()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim does not exist at path: '{prim_path}'")

    prop = stage.GetPropertyAtPath(prop_path)
    if not prop:
        if type_to_create_if_not_exist is None:
            logger.error(f"Property {prop_path} does not exist and 'type_to_create_if_not_exist' was not provided.")
            return False
        prop = prim.CreateAttribute(prop_path.name, type_to_create_if_not_exist, is_custom)
        if not prop:
            logger.error(f"Failed to get or create property at path: '{prop_path}'")
            return False

    if value is None:
        return bool(prop.Clear())
    return bool(prop.Set(value, Usd.TimeCode.Default()))


"""
Exporting.
"""


def export_prim_to_file(
    path: str | Sdf.Path,
    source_prim_path: str | Sdf.Path,
    target_prim_path: str | Sdf.Path | None = None,
    stage: Usd.Stage | None = None,
):
    """Exports a prim from a given stage to a USD file.

    The function creates a new layer at the provided path and copies the prim to the layer.
    It sets the copied prim as the default prim in the target layer. Additionally, it updates
    the stage up-axis and meters-per-unit to match the current stage.

    Args:
        path: The filepath path to export the prim to.
        source_prim_path: The prim path to export.
        target_prim_path: The prim path to set as the default prim in the target layer.
            Defaults to None, in which case the source prim path is used.
        stage: The stage where the prim exists. Defaults to None, in which case the
            current stage is used.

    Raises:
        ValueError: If the prim paths are not global (i.e: do not start with '/').
    """
    from pxr import Sdf, Usd, UsdGeom  # noqa: PLC0415

    # get stage handle
    if stage is None:
        stage = get_current_stage()

    # automatically casting to str in case args
    # are path types
    path = str(path)
    source_prim_path = str(source_prim_path)
    if target_prim_path is not None:
        target_prim_path = str(target_prim_path)

    if not source_prim_path.startswith("/"):
        raise ValueError(f"Source prim path '{source_prim_path}' is not global. It must start with '/'.")
    if target_prim_path is not None and not target_prim_path.startswith("/"):
        raise ValueError(f"Target prim path '{target_prim_path}' is not global. It must start with '/'.")

    # get root layer
    source_layer = stage.GetRootLayer()

    # only create a new layer if it doesn't exist already
    target_layer = Sdf.Find(path)
    if target_layer is None:
        target_layer = Sdf.Layer.CreateNew(path)
    # open the target stage
    target_stage = Usd.Stage.Open(target_layer)

    # update stage data
    UsdGeom.SetStageUpAxis(target_stage, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(target_stage, UsdGeom.GetStageMetersPerUnit(stage))

    # specify the prim to copy
    source_prim_path = Sdf.Path(source_prim_path)
    if target_prim_path is None:
        target_prim_path = source_prim_path

    # copy the prim
    Sdf.CreatePrimInLayer(target_layer, target_prim_path)
    Sdf.CopySpec(source_layer, source_prim_path, target_layer, target_prim_path)
    # set the default prim
    target_layer.defaultPrim = Sdf.Path(target_prim_path).name
    # resolve paths so asset references remain valid from the new location
    resolve_paths(source_layer.identifier, target_layer.identifier)
    # save the stage
    target_layer.Save()


"""
Decorators
"""

# defined to help with type hinting: preserves the wrapped function's signature through decorators
P = ParamSpec("P")


# typing overloads for the two decorator forms: bare ``@apply_nested`` and ``@apply_nested(stop_on_success=...)``
@overload
def apply_nested(func: Callable[P, bool]) -> Callable[P, None]: ...


@overload
def apply_nested(*, stop_on_success: bool = ...) -> Callable[[Callable[P, bool]], Callable[P, None]]: ...


def apply_nested(func: Callable[..., bool] | None = None, *, stop_on_success: bool = True) -> Callable:
    """Decorator to apply a function to all prims under a specified prim-path.

    The function iterates over the provided prim path and all its children to apply input function
    to all prims under the specified prim path.

    If the function succeeds to apply to a prim and :paramref:`stop_on_success` is True (the default),
    it will not look at the children of that prim. This is based on the physics behavior that most
    nested schemas are not allowed. For example, it is not possible to have nested articulations.

    However, some schemas may legitimately nest. For instance, rigid bodies nest when an articulation
    is authored with child link prims under their parent link prim (as done by the URDF importer
    shipped with Isaac Sim 6.0 and later). Functions that write such schemas should be decorated with
    ``@apply_nested(stop_on_success=False)`` so that the traversal continues into the children of a
    prim even after the function succeeded on it.

    While traversing the prims under the specified prim path, the function will throw a warning if it
    does not succeed to apply the function to any prim. This is because the user may have intended to
    apply the function to a prim that does not have valid attributes, or the prim may be an instanced prim.

    Args:
        func: The function to apply to all prims under a specified prim-path. The function
            must take the prim-path and other arguments. It should return a boolean indicating whether
            the function succeeded or not.
        stop_on_success: Whether to skip the children of a prim once the function succeeds on it.
            Defaults to True, which is correct for schemas that cannot nest. Set to False for schemas
            that may nest (e.g. rigid bodies inside an articulation) so every matching descendant is
            visited.

    Returns:
        The wrapped function that applies the function to all prims under a specified prim-path and
        returns None. When called without :paramref:`func`, returns a decorator producing such a
        wrapped function.

    Raises:
        ValueError: If the prim-path does not exist on the stage.
    """

    def decorator(func: Callable[..., bool]) -> Callable[..., None]:
        @functools.wraps(func)
        def wrapper(prim_path: str | Sdf.Path, *args, **kwargs) -> None:
            # map args and kwargs to function signature so we can get the stage
            # note: we do this to check if stage is given in arg or kwarg
            sig = inspect.signature(func)
            bound_args = sig.bind(prim_path, *args, **kwargs)
            # get current stage
            stage = bound_args.arguments.get("stage")
            if stage is None:
                stage = get_current_stage()

            # get USD prim
            prim: Usd.Prim = stage.GetPrimAtPath(prim_path)
            # check if prim is valid
            if not prim.IsValid():
                raise ValueError(f"Prim at path '{prim_path}' is not valid.")
            # add iterable to check if property was applied on any of the prims
            count_success = 0
            instanced_prim_paths = []
            # iterate over all prims under prim-path
            all_prims = [prim]
            while len(all_prims) > 0:
                # get current prim
                child_prim = all_prims.pop(0)
                child_prim_path = child_prim.GetPath().pathString  # type: ignore
                # check if prim is a prototype
                if child_prim.IsInstance():
                    instanced_prim_paths.append(child_prim_path)
                    continue
                # set properties
                success = func(child_prim_path, *args, **kwargs)
                if success:
                    count_success += 1
                # on success, skip children only for schemas that cannot nest; otherwise keep
                # descending so nested occurrences (e.g. rigid bodies under a parent link) are visited
                if not success or not stop_on_success:
                    all_prims += child_prim.GetChildren()
            # check if we were successful in applying the function to any prim
            if count_success == 0:
                logger.warning(
                    f"Could not perform '{func.__name__}' on any prims under: '{prim_path}'."
                    " This might be because of the following reasons:"
                    "\n\t(1) The desired attribute does not exist on any of the prims."
                    "\n\t(2) The desired attribute exists on an instanced prim."
                    f"\n\t\tDiscovered list of instanced prim paths: {instanced_prim_paths}"
                )

        return wrapper

    # support both ``@apply_nested`` and ``@apply_nested(stop_on_success=...)`` usages
    if func is None:
        return decorator
    return decorator(func)


def clone(func: Callable) -> Callable:
    """Decorator for cloning a prim based on matching prim paths of the prim's parent.

    The decorator checks if the parent prim path matches any prim paths in the stage. If so, it clones the
    spawned prim at each matching prim path. For example, if the input prim path is: ``/World/Table_[0-9]/Bottle``,
    the decorator will clone the prim at each matching prim path of the parent prim: ``/World/Table_0/Bottle``,
    ``/World/Table_1/Bottle``, etc.

    Note:
        For matching prim paths, the decorator assumes that valid prims exist for all matching prim paths.
        In case no matching prim paths are found, the decorator raises a ``RuntimeError``.

    Args:
        func: The function to decorate.

    Returns:
        The decorated function that spawns the prim and clones it at each matching prim path.
        It returns the spawned source prim, i.e., the first prim in the list of matching prim paths.
    """

    @functools.wraps(func)
    def wrapper(prim_path: str | Sdf.Path, cfg: SpawnerCfg, *args, **kwargs):
        from pxr import Sdf  # noqa: PLC0415

        # get stage handle
        stage = get_current_stage()

        # cast prim_path to str type in case its an Sdf.Path
        prim_path = str(prim_path)
        # check prim path is global
        if not prim_path.startswith("/"):
            raise ValueError(f"Prim path '{prim_path}' is not global. It must start with '/'.")
        # resolve: {SPAWN_NS}/AssetName
        # note: this assumes that the spawn namespace already exists in the stage
        # split on separators only: a segment wildcard is written as a character class whose
        # text contains a '/' that is not a separator.
        *root_segments, asset_path = split_path_expr(prim_path)
        root_path = "/".join(root_segments)
        # check if input is a regex expression
        # note: a valid prim path can only contain alphanumeric characters, underscores, and forward slashes
        is_regex_expression = re.match(r"^[a-zA-Z0-9/_]+$", root_path) is None

        # resolve matching prims for source prim path expression
        if is_regex_expression and root_path != "":
            source_prim_paths = find_matching_prim_paths(root_path)
            # if no matching prims are found, raise an error
            if len(source_prim_paths) == 0:
                raise RuntimeError(
                    f"Unable to find source prim path: '{root_path}'. Please create the prim before spawning."
                )
        else:
            source_prim_paths = [root_path]

        # Build a prototype prim path to spawn once, then copy to ALL matching parents.
        #
        # Octi: Leaf note wild card and root not wild card should be treated differently:
        #   (A) ".*" in root_path  e.g. /World/Origin_0.*/CameraSensor
        #       source_prim_paths holds ALL matching parent prims already in the stage.
        #       We spawn the child once at source_prim_paths[0] as the prototype, then
        #       Sdf.CopySpec it to every remaining parent so every parent ends up with
        #       the child prim.
        #
        #   (B) ".*" in asset_path only  e.g. /World/template/Object/proto_asset_.*
        #       No matching prims exist yet; source_prim_paths == [root_path] (one entry).
        #       Replacing ".*" → "0" in asset_path gives the intended name proto_asset_0.
        #       No copy step runs because there is only one parent.
        #
        prim_spawn_path = f"{source_prim_paths[0]}/{asset_path.replace('.*', '0')}"
        # spawn single instance
        prim = func(prim_spawn_path, cfg, *args, **kwargs)
        if hasattr(cfg, "visible"):
            set_prim_visibility(prim, cfg.visible)
        # set the semantic annotations; labels do not allow spaces
        if hasattr(cfg, "semantic_tags") and cfg.semantic_tags is not None:
            for semantic_type, semantic_value in cfg.semantic_tags:
                add_labels(
                    prim,
                    labels=[semantic_value.replace(" ", "_")],
                    instance_name=semantic_type.replace(" ", "_"),
                    overwrite=False,
                )
        # activate rigid body contact sensors (lazy import to avoid circular import with schemas)
        if hasattr(cfg, "activate_contact_sensors") and cfg.activate_contact_sensors:
            from ..schemas import schemas as _schemas

            _schemas.activate_contact_sensors(prim_spawn_path)
        # clone asset using cloner API
        if len(source_prim_paths) > 1:
            # the leaf may carry an index slot as a segment wildcard; normalizing to glob
            # collapses its spellings to the single '*' that the index replaces.
            sanitized_asset = path_expr_to_glob(asset_path).replace("*", "0")
            rl = stage.GetRootLayer()
            with Sdf.ChangeBlock():
                for src_parent in source_prim_paths[1:]:
                    dest_path = f"{src_parent}/{sanitized_asset}"
                    Sdf.CreatePrimInLayer(rl, dest_path)
                    Sdf.CopySpec(rl, Sdf.Path(prim_spawn_path), rl, Sdf.Path(dest_path))
        # return the source prim
        return prim

    return wrapper


"""
Material bindings.
"""


@apply_nested
def bind_visual_material(
    prim_path: str | Sdf.Path,
    material_path: str | Sdf.Path,
    stage: Usd.Stage | None = None,
    stronger_than_descendants: bool = True,
):
    """Bind a visual material to a prim.

    The binding is authored using the standard OpenUSD :class:`UsdShade.MaterialBindingAPI`.

    .. note::
        The function is decorated with :meth:`apply_nested` to allow applying the function to a prim path
        and all its descendants.

    Args:
        prim_path: The prim path where to apply the material.
        material_path: The prim path of the material to apply.
        stage: The stage where the prim and material exist.
            Defaults to None, in which case the current stage is used.
        stronger_than_descendants: Whether the material should override the material of its descendants.
            Defaults to True.

    Raises:
        ValueError: If the provided prim paths do not exist on stage.
    """
    from pxr import UsdShade  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Target prim '{prim_path}' does not exist.")
    material_prim = stage.GetPrimAtPath(material_path)
    if not material_prim.IsValid():
        raise ValueError(f"Visual material '{material_path}' does not exist.")

    binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
    material = UsdShade.Material(material_prim)
    if stronger_than_descendants:
        binding_strength = UsdShade.Tokens.strongerThanDescendants
    else:
        binding_strength = UsdShade.Tokens.weakerThanDescendants
    return binding_api.Bind(material, bindingStrength=binding_strength)


@apply_nested
def bind_physics_material(
    prim_path: str | Sdf.Path,
    material_path: str | Sdf.Path,
    stage: Usd.Stage | None = None,
    stronger_than_descendants: bool = True,
):
    """Bind a physics material to a prim.

    `Physics material`_ can be applied only to a prim with physics-enabled on them. This includes collision APIs,
    deformable APIs, and particle systems. In case the prim does not have
    any of these APIs, the function will not apply the material and return False.

    .. note::
        The function is decorated with :meth:`apply_nested` to allow applying the function to a prim path
        and all its descendants.

    .. _Physics material: https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.sim.html#isaaclab.sim.SimulationCfg.physics_material

    Args:
        prim_path: The prim path where to apply the material.
        material_path: The prim path of the material to apply.
        stage: The stage where the prim and material exist.
            Defaults to None, in which case the current stage is used.
        stronger_than_descendants: Whether the material should override the material of its descendants.
            Defaults to True.

    Raises:
        ValueError: If the provided prim paths do not exist on stage.
    """
    from pxr import UsdPhysics, UsdShade  # noqa: PLC0415

    if stage is None:
        stage = get_current_stage()

    # check if prim and material exists
    if not stage.GetPrimAtPath(prim_path).IsValid():
        raise ValueError(f"Target prim '{material_path}' does not exist.")
    if not stage.GetPrimAtPath(material_path).IsValid():
        raise ValueError(f"Physics material '{material_path}' does not exist.")
    prim = stage.GetPrimAtPath(prim_path)

    # only physics-enabled prims can carry a physics material
    is_physics_prim = (
        "PhysxSceneAPI" in prim.GetAppliedSchemas()
        or prim.HasAPI(UsdPhysics.CollisionAPI)
        or has_deformable_body_api(prim)
        or has_deformable_curve_api(prim)
        or prim.GetTypeName() == "PhysxParticleSystem"
    )
    if not is_physics_prim:
        logger.debug(
            f"Cannot apply physics material '{material_path}' on prim '{prim_path}'. It is neither a"
            " PhysX scene, collider, deformable, or particle system."
        )
        return False

    # obtain material binding API
    if prim.HasAPI(UsdShade.MaterialBindingAPI):
        material_binding_api = UsdShade.MaterialBindingAPI(prim)
    else:
        material_binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
    material = UsdShade.Material(stage.GetPrimAtPath(material_path))
    if stronger_than_descendants:
        binding_strength = UsdShade.Tokens.strongerThanDescendants
    else:
        binding_strength = UsdShade.Tokens.weakerThanDescendants
    material_binding_api.Bind(material, bindingStrength=binding_strength, materialPurpose="physics")  # type: ignore
    return True


"""
USD References and Variants.
"""


def add_usd_reference(
    prim_path: str,
    usd_path: str,
    prim_type: str = "Xform",
    stage: Usd.Stage | None = None,
    variants: object | dict[str, str] | None = None,
) -> Usd.Prim:
    """Adds a USD reference at the specified prim path on the provided stage.

    This function adds a reference to an external USD file at the specified prim path on the provided stage.
    If the prim does not exist, it will be created with the specified type.

    The file is localized in the stage's resolver context before any prim is authored.

    USD does not convert units across a reference: the stage that assembles assets corrects them. When the file's
    ``metersPerUnit`` or ``kilogramsPerUnit`` differs from the stage's, the prim is converted to the stage's units
    with opinions on the stage, after the variants are selected. The file itself is unchanged.

    * A ``xformOp:scale:unitsResolve`` op, the correction the Omniverse Metrics Assembler authors, scales every
      spatial value of the prim's contents, such as geometry, joint frames and centers of mass.
    * The standard USD physics values that transforms do not scale are converted: mass, density, inertia,
      prismatic and distance joint limits, world-anchored joint frames, linear drive targets, and drive gains,
      force limits and break forces.
    * Backend-specific physics values, physics values inside instances, and the up axis are not converted.
      A warning names them.

    A file without authored units is in the stage's units. A stage without authored ``metersPerUnit`` is in
    centimeters, USD's fallback, so a file in other units is refused rather than converted on that fallback.

    Args:
        prim_path: The prim path where the reference will be attached.
        usd_path: The path to USD file to reference.
        prim_type: The type of prim to create if it doesn't exist. Defaults to "Xform".
        stage: The stage to add the reference to. Defaults to None, in which case the current stage is used.
        variants: Variant selections on the referenced asset, made before its units are converted.
            Defaults to None.

    Returns:
        The USD prim at the specified prim path.

    Raises:
        FileNotFoundError: When the input USD file is not found at the specified path.
        RuntimeError: When retrieving the file or adding the USD reference fails.
        ValueError: When the file's ``metersPerUnit`` differs from the stage's and the stage authors none.
    """
    from pxr import Ar, Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    stage = get_current_stage() if stage is None else stage
    with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
        usd_path = retrieve_file_path(usd_path)
    # the file's units are read before the stage changes, so a refused file leaves the stage as it was
    layer = Sdf.Layer.FindOrOpen(usd_path)
    metadata = None if layer is None else layer.pseudoRoot
    # stage units per file unit, which convert the file's values
    length = (
        metadata.GetInfo(UsdGeom.Tokens.metersPerUnit) / UsdGeom.GetStageMetersPerUnit(stage)
        if metadata is not None and metadata.HasInfo(UsdGeom.Tokens.metersPerUnit)
        else 1.0
    )
    if not math.isclose(length, 1.0, rel_tol=1e-6) and not UsdGeom.StageHasAuthoredMetersPerUnit(stage):
        raise ValueError(
            f"Cannot reference '{usd_path}' at '{prim_path}': the stage authors no metersPerUnit, which USD reads as"
            f" centimeters, so the file would be scaled by {length:g}. Create the stage with create_new_stage() or"
            " create_private_stage(), or author its units with UsdGeom.SetStageMetersPerUnit()."
        )
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        prim = stage.DefinePrim(prim_path, prim_type)

    if not prim.GetReferences().AddReference(usd_path):
        raise RuntimeError(
            f"Unable to add USD reference to the prim at path: {prim_path} from the USD file at path: {usd_path}"
        )
    if variants:
        select_usd_variants(prim_path, variants, stage=stage)

    if metadata is None:
        return prim
    up_axis = metadata.GetInfo(UsdGeom.Tokens.upAxis)
    if metadata.HasInfo(UsdGeom.Tokens.upAxis) and up_axis != UsdGeom.GetStageUpAxis(stage):
        logger.warning(f"'{usd_path}' is {up_axis}-up, unlike the stage; its up axis is not converted.")
    mass = (
        metadata.GetInfo(UsdPhysics.Tokens.kilogramsPerUnit) / UsdPhysics.GetStageKilogramsPerUnit(stage)
        if metadata.HasInfo(UsdPhysics.Tokens.kilogramsPerUnit)
        else 1.0
    )
    # units authored in single precision differ from the stage's beyond the seventh digit
    if math.isclose(length, 1.0, rel_tol=1e-6) and math.isclose(mass, 1.0, rel_tol=1e-6):
        return prim

    def from_file(attr: Usd.Attribute) -> bool:
        """Whether the strongest opinion of the attribute comes from the file rather than from the stage."""
        specs = attr.GetPropertyStack()
        return bool(specs) and specs[0].layer not in stage.GetLayerStack()

    if not math.isclose(length, 1.0, rel_tol=1e-6):
        if prim.IsA(UsdGeom.Xformable):
            xformable = UsdGeom.Xformable(prim)
            ops = {op.GetName(): op for op in xformable.GetOrderedXformOps()}
            # the file's own root transform places the prim in its parent, outside the correction below
            for op in ops.values():
                value = op.Get()
                if value is None or not from_file(op.GetAttr()):
                    continue
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    op.Set(value * length)
                elif op.GetOpType() == UsdGeom.XformOp.TypeTransform:
                    op.Set(value.SetTranslateOnly(value.ExtractTranslation() * length))
            correction = ops.get("xformOp:scale:unitsResolve")
            if correction is None:
                xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, "unitsResolve").Set(Gf.Vec3d(length))
            else:
                correction.Set(correction.Get() * length)
        else:
            logger.warning(f"'{prim_path}' is not Xformable; the lengths of '{usd_path}' are not converted.")
    unconverted = set()
    for descendant in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        for attr in descendant.GetAuthoredAttributes():
            name = attr.GetName()
            if name.startswith(("physx", "newton", "mjc")):
                unconverted.add(attr.GetNamespace())
                continue
            mass_power, length_power = _physics_unit_powers(descendant, name)
            if not (mass_power or length_power) or not from_file(attr):
                continue
            value = attr.Get()
            if value is None:
                continue
            # instance proxies cannot take opinions
            if descendant.IsInstanceProxy():
                unconverted.add(f"{name} in instances")
            else:
                attr.Set(value * mass**mass_power * length**length_power)
    if unconverted:
        logger.warning(f"Physics values of '{usd_path}' not converted to the stage's units: {sorted(unconverted)}.")
    return prim


def get_usd_references(prim_path: str, stage: Usd.Stage | None = None) -> list[str]:
    """Gets the USD references at the specified prim path on the provided stage.

    Args:
        prim_path: The prim path to get the USD references from.
        stage: The stage to get the USD references from. Defaults to None, in which case the current stage is used.

    Returns:
        A list of USD reference paths.

    Raises:
        ValueError: If the prim at the specified path is not valid.
    """
    stage = get_current_stage() if stage is None else stage
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")
    return [str(ref.assetPath) for prim_spec in prim.GetPrimStack() for ref in prim_spec.referenceList.prependedItems]


def select_usd_variants(prim_path: str, variants: object | dict[str, str], stage: Usd.Stage | None = None):
    """Sets the variant selections from the specified variant sets on a USD prim.

    `USD Variants`_ are a very powerful tool in USD composition that allows prims to have different options on
    a single asset. This can be done by modifying variations of the same prim parameters per variant option in a set.
    This function acts as a script-based utility to set the variant selections for the specified variant sets on a
    USD prim.

    The function takes a dictionary or a config class mapping variant set names to variant selections. For instance,
    if we have a prim at ``"/World/Table"`` with two variant sets: "color" and "size", we can set the variant
    selections as follows:

    .. code-block:: python

        select_usd_variants(
            prim_path="/World/Table",
            variants={
                "color": "red",
                "size": "large",
            },
        )

    Alternatively, we can use a config class to define the variant selections:

    .. code-block:: python

        @configclass
        class TableVariants:
            color: Literal["blue", "red"] = "red"
            size: Literal["small", "large"] = "large"


        select_usd_variants(
            prim_path="/World/Table",
            variants=TableVariants(),
        )

    Args:
        prim_path: The path of the USD prim.
        variants: A dictionary or config class mapping variant set names to variant selections.
        stage: The USD stage. Defaults to None, in which case, the current stage is used.

    A variant set the prim does not have is skipped with a warning, so one configuration can spawn
    assets that expose different options. A set that exists but does not offer the requested variant
    is an error: USD accepts the selection and composes the prim as if nothing were selected, so the
    asset would silently spawn without the description the variant carries.

    Raises:
        ValueError: If the prim at the specified path is not valid, or if a variant set on the prim
            does not offer the requested variant.

    .. _USD Variants: https://graphics.pixar.com/usd/docs/USD-Glossary.html#USDGlossary-Variant
    """
    # get stage handle
    if stage is None:
        stage = get_current_stage()

    # Obtain prim
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError(f"Prim at path '{prim_path}' is not valid.")
    # Convert to dict if we have a configclass object.
    if not isinstance(variants, dict):
        variants = to_dict(variants)  # type: ignore

    existing_variant_sets = prim.GetVariantSets()
    for variant_set_name, variant_selection in variants.items():  # type: ignore
        # Check if the variant set exists on the prim.
        if not existing_variant_sets.HasVariantSet(variant_set_name):
            logger.warning(f"Variant set '{variant_set_name}' does not exist on prim '{prim_path}'.")
            continue

        variant_set = existing_variant_sets.GetVariantSet(variant_set_name)
        # USD accepts a selection naming a variant the set does not offer, and the prim then
        # composes as if nothing were selected, so reject it instead of spawning a silently
        # incomplete asset.
        available = variant_set.GetVariantNames()
        if variant_selection not in available:
            raise ValueError(
                f"Variant set '{variant_set_name}' on prim '{prim_path}' does not offer variant"
                f" '{variant_selection}'. Available variants: {available}."
            )
        # Only set the variant selection if it is different from the current selection.
        if variant_set.GetVariantSelection() != variant_selection:
            variant_set.SetVariantSelection(variant_selection)
            logger.info(
                f"Setting variant selection '{variant_selection}' for variant set '{variant_set_name}' on"
                f" prim '{prim_path}'."
            )


"""
Internal Helpers.
"""


def _to_tuple(value: Any) -> tuple[float, ...]:
    """Convert various sequence types to a Python tuple of floats.

    This function provides robust conversion from different array-like types (list, tuple, numpy array,
    torch tensor) to Python tuples. It handles edge cases like malformed sequences, CUDA tensors,
    and arrays with singleton dimensions.

    Args:
        value: A sequence-like object containing floats. Supported types include:
            - Python list or tuple
            - NumPy array (any device)
            - PyTorch tensor (CPU or CUDA)
            - Mixed sequences with numpy/torch scalar items and float values

    Returns:
        A one-dimensional tuple of floats.

    Raises:
        ValueError: If the input value is not one-dimensional after squeezing singleton dimensions.

    Example:
        >>> import torch
        >>> import numpy as np
        >>>
        >>> _to_tuple([1.0, 2.0, 3.0])
        (1.0, 2.0, 3.0)
        >>> _to_tuple(torch.tensor([[1.0, 2.0]]))  # Squeezes first dimension
        (1.0, 2.0)
        >>> _to_tuple(np.array([1.0, 2.0, 3.0]))
        (1.0, 2.0, 3.0)
        >>> _to_tuple((1.0, 2.0, 3.0))
        (1.0, 2.0, 3.0)

    """
    # plain sequences (possibly mixing numpy/torch scalars and floats) are normalized through a tensor
    if not hasattr(value, "tolist"):
        value = torch.tensor(value, device="cpu", dtype=torch.float)
    # drop singleton dimensions, e.g. shape (1, 3) -> (3,)
    if value.ndim != 1:
        value = value.squeeze()
    if value.ndim != 1:
        raise ValueError(f"Input value is not one dimensional: {value.shape}")
    return tuple(value.tolist())


def _physics_unit_powers(prim: Usd.Prim, name: str) -> tuple[int, int]:
    """Return the mass and length powers in the unit of a standard USD physics value that transforms do not scale.

    Spatial values, such as joint frames and centers of mass, follow the prim's transform. They return
    ``(0, 0)``, as do angles, dimensionless values and the attributes of other schemas.

    Args:
        prim: The prim that has the attribute.
        name: The name of the attribute.

    Returns:
        The powers of the mass unit and the length unit.
    """
    from pxr import UsdPhysics  # noqa: PLC0415

    kind, *parts = name.split(":")
    if kind in ("limit", "drive") and len(parts) == 3 and parts[1] == "physics":
        axis, _, field = parts
        linear = axis in ("linear", "transX", "transY", "transZ", "distance")
        if kind == "limit" or field in ("targetPosition", "targetVelocity"):
            return 0, int(linear)
        if field == "maxForce":
            return 1, 1 if linear else 2
        if field in ("stiffness", "damping") and UsdPhysics.DriveAPI(prim, axis).GetTypeAttr().Get() != "acceleration":
            return 1, 0 if linear else 2
        return 0, 0
    if name in ("physics:lowerLimit", "physics:upperLimit"):
        return (0, 1) if prim.IsA(UsdPhysics.PrismaticJoint) else (0, 0)
    if name in ("physics:localPos0", "physics:localPos1"):
        # a joint side without a body is anchored in world space, which the prim's transform does not reach
        body = prim.GetRelationship(f"physics:body{name[-1]}")
        return (0, 0) if body and body.GetTargets() else (0, 1)
    return {
        "physics:mass": (1, 0),
        "physics:density": (1, -3),
        "physics:diagonalInertia": (1, 2),
        "physics:breakForce": (1, 1),
        "physics:breakTorque": (1, 2),
        "physics:minDistance": (0, 1),
        "physics:maxDistance": (0, 1),
    }.get(name, (0, 0))
