# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared asset adaptations for the Deploy tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils

if TYPE_CHECKING:
    from pxr import Usd


@sim_utils.clone
def spawn_stand(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the stand and correct its mislabeled face-varying visual normals.

    The stand's Base mesh authors one normal per face corner with vertex interpolation.
    Override only the interpolation in the spawned stage so Newton can import the visual.
    """
    from pxr import UsdGeom

    root = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    visuals = root.GetChild("Visuals")
    mesh = UsdGeom.Mesh(visuals.GetChild("Base"))
    normals = mesh.GetNormalsAttr().Get()
    if (
        normals is not None
        and mesh.GetNormalsInterpolation() == UsdGeom.Tokens.vertex
        and len(normals) != len(mesh.GetPointsAttr().Get())
        and len(normals) == len(mesh.GetFaceVertexIndicesAttr().Get())
    ):
        # Instance proxies cannot receive overrides. Keep collision instancing intact.
        visuals.SetInstanceable(False)
        UsdGeom.Mesh(visuals.GetChild("Base")).SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    return root
