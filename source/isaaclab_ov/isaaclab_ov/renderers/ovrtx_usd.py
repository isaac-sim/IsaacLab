# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD manipulation for OVRTX: Render scope building, camera injection, and stage prim activation."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

import warp as wp

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from isaaclab.renderers.rtx_renderer_cfg import (
    RTX_ATTRIBUTES,
    RtxRenderMode,
    RtxRenderSettingsCfg,
    resolve_rtx_render_mode,
)

if TYPE_CHECKING:
    from isaaclab.renderers.sensor_render_spec import SensorRenderSpec

    from .ovrtx_renderer import OVRTXCameraRenderData, OVRTXRenderProduct

logger = logging.getLogger(__name__)


def resolve_env_light_partitions(
    stage: Usd.Stage,
    env_paths: Sequence[str],
    *,
    copies: Sequence[tuple[str, Sequence[str]]] = (),
) -> dict[str, str]:
    """Resolve scene-partition tokens for environment-owned lights and their copies."""
    partitions = {Sdf.Path(path): f"env_{index}" for index, path in enumerate(env_paths)}
    roots: dict[Sdf.Path, list[Sdf.Path]] = {path: [] for path in partitions if stage.GetPrimAtPath(path)}
    for source, destinations in copies:
        source_path = Sdf.Path(source)
        if not stage.GetPrimAtPath(source_path):
            continue
        roots.setdefault(source_path, []).extend(map(Sdf.Path, destinations))

    assignments: dict[str, str] = {}
    has_instance_proxy = False
    for source_path, destinations in roots.items():
        for prim in Usd.PrimRange(stage.GetPrimAtPath(source_path), Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdLux.LightAPI):
                continue
            path = prim.GetPath()
            targets = (path, *(path.ReplacePrefix(source_path, destination) for destination in destinations))
            resolved = []
            for target in targets:
                ancestor = target
                while ancestor != Sdf.Path.absoluteRootPath:
                    if ancestor in partitions:
                        resolved.append((str(target), partitions[ancestor]))
                        break
                    ancestor = ancestor.GetParentPath()
            if prim.IsInstanceProxy():
                if resolved:
                    has_instance_proxy = True
            else:
                assignments.update(resolved)

    if has_instance_proxy:
        logger.warning(
            "Lights inside USD instances cannot be assigned to environment scene partitions and may affect other"
            " environments."
        )
    return assignments


def environment_sensor_paths(
    env_paths: Sequence[str], prim_paths: list[str], count: int, *, environment_order: bool = False
) -> tuple[list[str], list[str]]:
    """Expand a cloned sensor to one prim per environment and return its partition tokens.

    Native cloning may leave only the source prim in USD. The suffix below its environment
    root is applied to every path in the clone plan. A shorter list is completed that way.
    ``environment_order`` also replaces a complete list with the clone-plan order when it
    names the same prims, so tile ``i`` is environment ``i``. Otherwise a complete list keeps
    its supplied order. Paths outside a cloned environment are unchanged and have no tokens.
    """
    env_partitions = {Sdf.Path(path): f"env_{i}" for i, path in enumerate(env_paths)}
    source_root = next((root for root in Sdf.Path(prim_paths[0]).GetPrefixes() if root in env_partitions), None)
    if source_root is None:
        return prim_paths, []
    suffix = prim_paths[0][len(str(source_root)) :]
    ordered = [path + suffix for path in env_paths]
    if len(prim_paths) < count or (environment_order and set(ordered) == set(prim_paths)):
        prim_paths = ordered
    partitions = [
        next(env_partitions[root] for root in Sdf.Path(path).GetPrefixes() if root in env_partitions)
        for path in prim_paths
    ]
    return prim_paths, partitions


def object_scales(stage: Usd.Stage, copies, object_paths: Sequence[str], device: str) -> wp.array | None:
    """Restore authored scales for world poses of original objects and their native copies."""
    # SDP poses omit scale. Include native copies that do not exist on the authored USD stage.
    scales_by_path = {}
    xform_cache = UsdGeom.XformCache()
    for root, targets in copies:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if not prim.IsA(UsdGeom.Xformable):
                continue
            scale = tuple(map(float, Gf.Transform(xform_cache.GetLocalToWorldTransform(prim)).GetScale()))
            if not all(math.isclose(axis, 1.0, rel_tol=1e-6, abs_tol=1e-6) for axis in scale):
                path = str(prim.GetPath())
                scales_by_path[path] = scale
                scales_by_path.update((target + path[len(root) :], scale) for target in targets)
    # No override lets renderers share SDP's publication instead of multiplying by ones.
    if any(path in scales_by_path for path in object_paths):
        scales = [scales_by_path.get(path, (1.0, 1.0, 1.0)) for path in object_paths]
        return wp.array(scales, dtype=wp.vec3f, device=device)
    return None


# Maps camera data types to (prim name, source name). Shared sources use one config.
# OVRTX keys ``frame.render_vars`` by the RenderVar prim path.
_RENDER_VAR_BY_DATA_TYPE: dict[str, tuple[str, str]] = {
    "rgb": ("LdrColor", "LdrColor"),
    "rgba": ("LdrColor", "LdrColor"),
    # Simple shading uses LdrColor in per-product RTX Minimal mode.
    "simple_shading_constant_diffuse": ("LdrColor", "LdrColor"),
    "simple_shading_diffuse_mdl": ("LdrColor", "LdrColor"),
    "simple_shading_full_mdl": ("LdrColor", "LdrColor"),
    "rgb_hdr": ("HdrColor", "HdrColor"),
    "albedo": ("albedo", "DiffuseAlbedoSD"),
    "depth": ("depth", "DistanceToImagePlaneSD"),
    "distance_to_image_plane": ("depth", "DistanceToImagePlaneSD"),
    # This source requires a distinct render-var prim.
    "distance_to_camera": ("DistanceToCameraSD", "DistanceToCameraSD"),
    "normals": ("NormalSD", "NormalSD"),
    "motion_vectors": ("TargetMotionSD", "TargetMotionSD"),
    "semantic_segmentation": ("semantic", "SemanticSegmentation"),
    "instance_segmentation": (
        "NonStableInstanceSegmentation",
        "NonStableInstanceSegmentation",
    ),
}

# Segmentation ID-map vars are authored alongside the pixel AOVs, not as camera data types.
_SEGMENTATION_MAP_RENDER_VARS: tuple[tuple[str, str], ...] = (
    ("StableIdSemanticIdMap", "StableIdSemanticIdMap"),
    ("StableIdMap", "StableIdMap"),
    ("SemanticIdMap", "SemanticIdMap"),
)

_RENDER_VAR_PRIM_NAME_BY_SOURCE: Mapping[str, str] = MappingProxyType(
    {source: name for name, source in (*_RENDER_VAR_BY_DATA_TYPE.values(), *_SEGMENTATION_MAP_RENDER_VARS)}
)


def get_render_var_configs(data_types: list[str], render_scope_name: str) -> list[tuple[str, str, str]]:
    """Return render-var configs for the requested camera outputs.

    Shared sources are de-duplicated. Segmentation requests also add their ID-map vars.

    Args:
        data_types: Requested camera data types.
        render_scope_name: Root scope containing the render product and its render vars.

    Returns:
        Render-var configs as (absolute prim path, prim name, source name) tuples.

    Raises:
        ValueError: If no outputs are requested or an output is unsupported.
    """
    if not data_types:
        raise ValueError("OVRTX render products require at least one output.")
    unsupported = set(data_types) - _RENDER_VAR_BY_DATA_TYPE.keys()
    if unsupported:
        raise ValueError(f"Unsupported OVRTX output types: {sorted(unsupported)}.")
    render_vars = list(dict.fromkeys(_RENDER_VAR_BY_DATA_TYPE[data_type] for data_type in data_types))

    # Author the ID-to-label map render vars needed to decode the segmentation info dicts.
    # instance_segmentation needs StableIdSemanticIdMap + StableIdMap to resolve each pixel to a prim path.
    if "instance_segmentation" in data_types:
        render_vars.append(_SEGMENTATION_MAP_RENDER_VARS[0])
        render_vars.append(_SEGMENTATION_MAP_RENDER_VARS[1])
    # SemanticIdMap resolves the semantic-ID-to-label mapping and is shared by both semantic_segmentation and
    # instance_segmentation, so it is authored once when either output is requested.
    if "semantic_segmentation" in data_types or "instance_segmentation" in data_types:
        render_vars.append(_SEGMENTATION_MAP_RENDER_VARS[2])
    return [(f"/{render_scope_name}/Vars/{name}", name, source) for name, source in render_vars]


def render_var_prim_names_by_source() -> Mapping[str, str]:
    """Return the scope-independent RenderVar prim name of every OVRTX render-var source.

    Returns:
        Read-only mapping of render-var source name to its RenderVar prim name.
    """
    return _RENDER_VAR_PRIM_NAME_BY_SOURCE


def render_var_prim_paths_by_source(render_scope_name: str) -> Mapping[str, str]:
    """Return the authored RenderVar prim path of every OVRTX render-var source.

    Args:
        render_scope_name: Root scope containing the render product and its render vars.

    Returns:
        Read-only mapping of render-var source name to the absolute path of the ``RenderVar``
        prim this module authors for it.
    """
    return MappingProxyType(
        {source: f"/{render_scope_name}/Vars/{name}" for source, name in _RENDER_VAR_PRIM_NAME_BY_SOURCE.items()}
    )


def build_render_product_as_string(
    spec: SensorRenderSpec,
    render_data: OVRTXCameraRenderData,
    *,
    device_id: int | None,
    enable_shadows: bool = False,
) -> str:
    """Build a complete render product USD layer as a string.

    The layer sets the camera scope as its default prim for referencing into OVRTX. It has one ``RenderProduct``
    prim for each render product of ``render_data``. The initial camera relationship targets only environment zero,
    whose camera is guaranteed to exist in the trimmed stage. Multi-environment rendering rewrites the relationships
    with the resolved camera paths after runtime cloning.

    Args:
        spec: Camera configuration, environment count, and camera paths.
        render_data: Camera's render scope and render products.
        device_id: CUDA device for the product buffers. Leave unset for native GPU selection.
        enable_shadows: Whether lights cast shadows in Minimal mode. Defaults to False.

    Returns:
        Render product USD layer, including the USDA header and default prim metadata.
    """
    data_types = list(spec.cfg.data_types)
    render_var_configs = get_render_var_configs(data_types, render_data.render_scope_name)
    render_mode, minimal_mode = resolve_rtx_render_mode(spec.cfg.render_settings, data_types)

    background_color = spec.cfg.background_color
    if background_color is None:
        bg_type_line = 'token omni:rtx:background:source:type = "domeLight"'
    else:
        r, g, b = background_color
        bg_type_line = (
            f'token omni:rtx:background:source:type = "color"\n'
            f"        color3f omni:rtx:background:source:color = ({r}, {g}, {b})"
        )

    # Minimal is the only OVRTX render mode with a shadow switch, so ``enable_shadows`` is authored
    # only there. The path-traced modes always trace shadows: ``omni:rtx:shadows:enabled`` exists as
    # a setting name and authors without error, but no path-tracing backend reads it.
    if render_mode == RtxRenderMode.REAL_TIME_PATH_TRACING:
        render_mode_lines = ['token omni:rtx:rendermode = "RealTimePathTracing"']
    elif render_mode == RtxRenderMode.MINIMAL:
        render_mode_lines = [
            'token omni:rtx:rendermode = "MinimalRendering"',
            f"int omni:rtx:minimal:mode = {minimal_mode}",
            f"bool omni:rtx:minimal:castShadows = {'true' if enable_shadows else 'false'}",
        ]
    else:
        raise ValueError(f"Unsupported OVRTX render mode {render_mode!r}.")

    # A tensor processor that reads HDR color, such as PPISP, needs Gaussian splats tonemapped with the rest of the
    # frame. OMPE-117939 tracks deprecation of the Gaussian skip-tonemapping setting.
    if any("rgb_hdr" in cfg.inputs for cfg in spec.cfg.tensor_processors):
        render_mode_lines.append("bool omni:rtx:gaussian:skipTonemapping:enabled = false")

    render_mode_block = "\n        ".join(render_mode_lines)
    ordered_vars = ", ".join(f"<{path}>" for path, _, _ in render_var_configs)
    render_var_defs = "\n".join(
        f'''        def RenderVar "{name}"
        {{
            uniform string sourceName = "{source}"
        }}'''
        for _, name, source in render_var_configs
    )

    device_attr = f"uint[] deviceIds = [{device_id}]" if device_id is not None else ""

    def product_block(product: OVRTXRenderProduct) -> str:
        tiled_width = product.num_cols * render_data.width
        tiled_height = product.num_rows * render_data.height
        return f'''def RenderProduct "{Sdf.Path(product.path).name}" (
        prepend apiSchemas = ["OmniRtxSettingsCommonAdvancedAPI_1"]
    ) {{
        rel camera = [<{render_data.products[0].camera_paths[0]}>]
        {device_attr}
        {bg_type_line}
        {render_mode_block}
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        rel orderedVars = [{ordered_vars}]
        uniform int2 resolution = ({tiled_width}, {tiled_height})
    }}'''

    product_blocks = "\n\n    ".join(product_block(product) for product in render_data.products)

    layer = f'''#usda 1.0
(defaultPrim = "{render_data.render_scope_name}")

def Scope "{render_data.render_scope_name}"
{{
    {product_blocks}

    def "Vars"
    {{
{render_var_defs}
    }}
}}
'''
    settings = spec.cfg.render_settings
    if not isinstance(settings, RtxRenderSettingsCfg):
        return layer
    attributes = dict(settings.attributes)
    for name, (field, usd_type) in RTX_ATTRIBUTES.items():
        if field not in ("render_mode", "shading_mode") and (value := getattr(settings, field)) is not None:
            attributes[name] = (usd_type, value)
    if not attributes:
        return layer
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().ImportFromString(layer)
    for product in render_data.products:
        prim = stage.GetPrimAtPath(product.path)
        for name, (type_name, value) in attributes.items():
            prim.CreateAttribute(name, getattr(Sdf.ValueTypeNames, type_name)).Set(value)
    return stage.GetRootLayer().ExportToString()


def build_lidar_render_product_as_string(
    *,
    render_scope_name: str,
    source_lidar_path: str,
    products: Sequence[OVRTXRenderProduct],
    device_id: int,
) -> str:
    """Build a lidar render-product layer for one or more environment ranges.

    The products have no resolution and no camera render mode. They share one point-cloud
    variable. Every product names the source lidar, which exists in the trimmed stage. After the
    layer is loaded, the first product's relationship is replaced with its own lidars. Each later
    product starts with the source lidar and then lists its own lidars, in environment order.

    Args:
        render_scope_name: Root scope containing the render products and the point-cloud variable.
        source_lidar_path: Absolute path of the source lidar prim. Every product names it.
        products: Render products in environment order. Each has a ``path``.
        device_id: CUDA device index the products are pinned to.

    Returns:
        USDA text for the lidar render products.
    """
    point_cloud = f"/{render_scope_name}/Vars/PointCloud"
    product_blocks = "\n\n".join(
        f'''    def RenderProduct "{Sdf.Path(product.path).name}"
    {{
        rel camera = [<{source_lidar_path}>]
        uint[] deviceIds = [{device_id}]
        rel orderedVars = [<{point_cloud}>]
    }}'''
        for product in products
    )
    return f'''#usda 1.0
(defaultPrim = "{render_scope_name}")

def Scope "{render_scope_name}"
{{
{product_blocks}

    def "Vars"
    {{
        def RenderVar "PointCloud"
        {{
            uniform string sourceName = "PointCloud"
            token[] channels = ["Coordinates", "Intensity", "Flags"]
        }}
    }}
}}
'''
