# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare a composed USD asset before scene placement."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np

from pxr import Ar, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

from ...utils.assets import retrieve_file_path
from ..utils.prims import select_usd_variants

logger = logging.getLogger(__name__)


def prepare_usd_asset(usd_path: str, stage: Usd.Stage, variants: object | dict[str, str] | None = None) -> str:
    """Resolve an asset and express its selected composition in the destination's units.

    Conversion bakes lengths and standard USD physics quantities into a detached layer, leaving source files
    unchanged. Compatible assets retain their references and variants; files without variant overrides are reused
    directly. Unauthored source metrics retain destination units, matching existing Lab assets. Nested references
    are interpreted as part of the source's composed stage;
    their own metadata does not override that stage's units or undo authored corrective transforms.

    Unit conversion snapshots the selected composition, including instances and time samples. Select variants
    before import when conversion is needed. Conversion covers UsdGeom geometry and standard UsdPhysics quantities.
    Up-axis conversion is not performed. Skeletal assets and backend-specific physics schemas with different units
    require conversion in the asset authoring pipeline.
    Custom scalar attributes have no unit contract and are preserved; point-valued attributes use length units.

    Args:
        usd_path: Source asset path, resolved in the destination stage's resolver context.
        stage: Destination stage defining length, mass and up-axis conventions.
        variants: Variant selections on the source default prim, before conversion and placement.

    Returns:
        Resolved or prepared USD file to reference.

    Raises:
        ValueError: If unit conversion requires an unsupported schema.
    """
    with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
        usd_path = retrieve_file_path(usd_path)
        source = Usd.Stage.Open(Sdf.Layer.FindOrOpen(usd_path), Sdf.Layer.CreateAnonymous())
    source.SetEditTarget(source.GetSessionLayer())
    if variants:
        select_usd_variants(str(source.GetDefaultPrim().GetPath()), variants, stage=source)
    length = UsdGeom.GetStageMetersPerUnit(stage)
    mass = UsdPhysics.GetStageKilogramsPerUnit(stage)
    source_length = UsdGeom.GetStageMetersPerUnit(source) if source.HasAuthoredMetadata("metersPerUnit") else length
    source_mass = (
        UsdPhysics.GetStageKilogramsPerUnit(source) if source.HasAuthoredMetadata("kilogramsPerUnit") else mass
    )
    length_ratio, mass_ratio = source_length / length, source_mass / mass
    if source.HasAuthoredMetadata("upAxis") and UsdGeom.GetStageUpAxis(source) != UsdGeom.GetStageUpAxis(stage):
        logger.warning("Asset %r has a different up axis; only length and mass units are converted.", usd_path)
    if length_ratio == mass_ratio == 1.0 and not variants:
        return usd_path

    if length_ratio == mass_ratio == 1.0:
        # Variant selections alone need an overlay, not a flattened copy of compatible geometry.
        layer = Sdf.Layer.CreateAnonymous()
        layer.TransferContent(source.GetSessionLayer())
        layer.subLayerPaths = [usd_path]
        layer.defaultPrim = source.GetDefaultPrim().GetName()
        prepared = Usd.Stage.Open(layer)
    else:
        # USD retains shared instance geometry as internal references in the flattened composition.
        prepared = Usd.Stage.Open(source.Flatten())
        for prim in prepared.TraverseAll():
            unsupported = [
                schema
                for schema in (prim.GetTypeName(), *prim.GetPrimTypeInfo().GetAppliedAPISchemas())
                if schema.startswith(("Physx", "Newton", "Mjc", "OmniPhysics", "Skel", "Skeleton", "BlendShape"))
            ]
            if unsupported:
                raise ValueError(
                    f"Convert '{usd_path}' before spawning: unit conversion does not support {unsupported}."
                )
        factors = dict.fromkeys(
            [
                "size",
                "radius",
                "height",
                "width",
                "length",
                "radius0",
                "radius1",
                "widths",
                "extent",
                "velocities",
                "accelerations",
                "physics:velocity",
                "physics:minDistance",
                "physics:maxDistance",
                "physics:gravityMagnitude",
                "focalLength",
                "focusDistance",
                "clippingRange",
                "horizontalAperture",
                "verticalAperture",
                "horizontalApertureOffset",
                "verticalApertureOffset",
                "stereoBaseline",
            ],
            length_ratio,
        ) | {
            "physics:mass": mass_ratio,
            "physics:density": mass_ratio / length_ratio**3,
            "physics:diagonalInertia": mass_ratio * length_ratio**2,
            "physics:breakForce": mass_ratio * length_ratio,
            "physics:breakTorque": mass_ratio * length_ratio**2,
        }
        with Sdf.ChangeBlock():
            for prim in prepared.TraverseAll():
                for attr in prim.GetAttributes():
                    name = attr.GetName()
                    if name == "extent" and not attr.HasAuthoredValue():
                        continue  # The extent plugin derives bounds from the converted geometry.
                    factor = factors.get(name, 1.0) if not attr.IsCustom() else 1.0
                    if (
                        prim.HasAPI(UsdLux.LightAPI)
                        and name in ("inputs:radius", "inputs:width", "inputs:height", "inputs:length")
                        or (
                            attr.GetTypeName().role == Sdf.ValueRoleNames.Point
                            or name.startswith("xformOp:translate")
                            or name in ("physics:lowerLimit", "physics:upperLimit")
                            and prim.IsA(UsdPhysics.PrismaticJoint)
                            or name.startswith("limit:")
                            and name.split(":")[1] in ("transX", "transY", "transZ")
                        )
                    ):
                        factor = length_ratio
                    elif not attr.IsCustom() and name.startswith("drive:"):
                        _, axis, _, field = name.split(":")
                        linear = axis in ("linear", "transX", "transY", "transZ")
                        if field in ("targetPosition", "targetVelocity"):
                            factor = length_ratio if linear else 1.0
                        elif field in ("stiffness", "damping"):
                            acceleration = UsdPhysics.DriveAPI(prim, axis).GetTypeAttr().Get() == "acceleration"
                            factor = 1.0 if acceleration else mass_ratio * length_ratio ** (0 if linear else 2)
                        elif field == "maxForce":
                            factor = mass_ratio * length_ratio ** (1 if linear else 2)
                    matrix = name.startswith("xformOp:transform")
                    planes = prim.IsA(UsdGeom.Camera) and name == "clippingPlanes"
                    if factor == 1.0 and not matrix and not planes:
                        continue
                    for time in (Usd.TimeCode.Default(), *attr.GetTimeSamples()):
                        value = attr.Get(time)
                        if value is None:
                            continue
                        if matrix:
                            value.SetTranslateOnly(value.ExtractTranslation() * length_ratio)
                        elif planes:
                            array = np.array(value)
                            if len(array):
                                array[:, 3] *= length_ratio
                            value = type(value).FromNumpy(array)
                        elif attr.GetTypeName().isArray:
                            value = type(value).FromNumpy(np.asarray(value) * factor)
                        else:
                            value *= factor
                        attr.Set(value, time)
    UsdGeom.SetStageMetersPerUnit(prepared, length)
    UsdPhysics.SetStageKilogramsPerUnit(prepared, mass)
    # A scene may be exported and reopened in another process: references must never target anonymous layers.
    output = str(Path(tempfile.mkdtemp(prefix="isaaclab_usd_")) / "asset.usd")
    if not prepared.GetRootLayer().Export(output):
        raise RuntimeError(f"Could not save the prepared asset: {usd_path}")
    return output
