# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the H2 tabletop scan as native USD Gaussians in each environment."""

from __future__ import annotations

import gzip
from typing import TYPE_CHECKING

import numpy as np

import isaaclab.sim as sim_utils

if TYPE_CHECKING:
    from pxr import Usd


def spawn_tabletop_scan(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Unpack IMG_6246 once in the source environment before USD replication.

    OVRTX renders the original OmniNuRecFieldAsset volume as bright tiles in the
    first environment of a replicated scene. Use the embedded Gaussian data directly.
    """
    from pxr import Ar, Sdf, UsdShade, Vt

    root = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    volume = root.GetPrimAtPath("gauss/BakedTransform/gauss")
    if not volume:
        raise FileNotFoundError(f"Missing Gaussian volume in {cfg.usd_path}")

    # Resolve the embedded payload through USD so local mirrors and USDZ references
    # follow the same path as the rest of the scene. Defer the optional OV dependency
    # until spawning so configuration discovery still works without the OV extras.
    # TODO: Once IMG_6246 ships as a native ParticleField3DGaussianSplat USD, use UsdFileCfg
    # directly and remove this decoder and the msgpack dependency.
    import msgpack

    density_field = volume.GetChild("density_field")
    asset = density_field.GetAttribute("filePath").Get() if density_field else None
    if not asset or not asset.resolvedPath:
        raise FileNotFoundError(f"Could not resolve the Gaussian payload in {cfg.usd_path}")
    payload = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(asset.resolvedPath))
    if payload is None:
        raise FileNotFoundError(f"Could not open the Gaussian payload at {asset.resolvedPath}")
    data = msgpack.unpackb(gzip.decompress(payload.GetBuffer()))["nre_data"]
    layer = data["config"]["layers"]["gaussians"]
    if (
        layer["precision"] != 16
        or layer["density_activation"] != "sigmoid"
        or layer["scale_activation"] != "exp"
        or layer["rotation_activation"] != "normalize"
        or layer["particle"]["radiance_sph_degree"] != 3
    ):
        raise ValueError(f"Unexpected Gaussian encoding in the H2 tabletop scan: {cfg.usd_path}")

    state = data["state_dict"]
    count = state[".gaussians_nodes.gaussians.positions.shape"][0]

    def read(name: str, channels: int) -> np.ndarray:
        key = f".gaussians_nodes.gaussians.{name}"
        if tuple(state[key + ".shape"]) != (count, channels):
            raise ValueError(f"Unexpected shape for {name} in {cfg.usd_path}")
        return np.frombuffer(state[key], dtype="<f2").reshape(count, channels).astype(np.float32)

    # Keep the arrays outside the replicated subtree. The class is abstract, so only
    # the references under each room's transform render a field.
    stage = root.GetStage()
    field = stage.CreateClassPrim("/__H2TabletopGaussians")
    field.SetTypeName("ParticleField3DGaussianSplat")
    types = Sdf.ValueTypeNames
    field.CreateAttribute("extent", types.Float3Array).Set(volume.GetAttribute("extent").Get())
    field.CreateAttribute("positions", types.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(read("positions", 3)))
    field.CreateAttribute("scales", types.Float3Array).Set(Vt.Vec3fArray.FromNumpy(np.exp(read("scales", 3))))
    opacity = 1.0 / (1.0 + np.exp(-read("densities", 1).ravel()))
    field.CreateAttribute("opacities", types.FloatArray).Set(Vt.FloatArray.FromNumpy(opacity))

    # NuRec stores wxyz. Vt.QuatfArray.FromNumpy reads xyzw.
    rotations = read("rotations", 4)
    norms = np.linalg.norm(rotations, axis=1, keepdims=True)
    if not (norms > 0).all():
        raise ValueError(f"Invalid Gaussian rotation in {cfg.usd_path}")
    rotations /= norms
    quaternions = Vt.QuatfArray.FromNumpy(np.roll(rotations, -1, axis=1))
    field.CreateAttribute("orientations", types.QuatfArray).Set(quaternions)
    coefficients = np.concatenate((read("features_albedo", 3), read("features_specular", 45)), axis=1)
    field.CreateAttribute("radiance:sphericalHarmonicsDegree", types.Int).Set(3)
    field.CreateAttribute("radiance:sphericalHarmonicsCoefficients", types.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(coefficients.reshape(-1, 3))
    )

    material = UsdShade.Material.Define(stage, root.GetPath().AppendChild("RoomMaterial"))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
    shader.SetSourceAsset(Sdf.AssetPath("ParticleFieldEmissive.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("ParticleFieldEmissive", "mdl")
    shader.CreateInput("emission_intensity", types.Float).Set(1.0)
    shader.CreateOutput("out", types.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    scan = stage.DefinePrim(volume.GetParent().GetPath().AppendChild("Gaussians"))
    scan.GetReferences().AddInternalReference(field.GetPath())
    UsdShade.MaterialBindingAPI.Apply(scan).Bind(material)
    volume.SetActive(False)
    return root
