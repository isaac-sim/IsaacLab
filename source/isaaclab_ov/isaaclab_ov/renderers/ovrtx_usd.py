# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD manipulation for OVRTX: Render scope building, camera injection, and stage prim activation."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

from pxr import Sdf, Usd

from isaaclab.renderers.rtx_renderer_cfg import RTX_MINIMAL_MODE_ATTR, RTX_RENDER_MODE_ATTR, resolve_rtx_render_mode

from .ovrtx_renderer_cfg import RtxRenderMode

if TYPE_CHECKING:
    from isaaclab.renderers.camera_render_spec import CameraRenderSpec

    from .ovrtx_renderer import OVRTXCameraRenderData, OVRTXRenderProduct

logger = logging.getLogger(__name__)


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
    spec: CameraRenderSpec,
    render_data: OVRTXCameraRenderData,
    *,
    device_id: int,
    enable_shadows: bool = False,
    wait_for_streaming: bool = False,
) -> str:
    """Build a complete render product USD layer as a string.

    The layer sets the camera scope as its default prim for referencing into OVRTX. It has one ``RenderProduct``
    prim for each render product of ``render_data``. The initial camera relationship targets only environment zero,
    whose camera is guaranteed to exist in the trimmed stage. Multi-environment rendering rewrites the relationships
    with the resolved camera paths after runtime cloning.

    Args:
        spec: Camera configuration, environment count, and camera paths.
        render_data: Camera's render scope and render products.
        device_id: CUDA device index the render product is pinned to, so its render var buffers are
            allocated on the same device as the Warp kernels that read them.
        enable_shadows: Whether lights cast shadows in Minimal mode. Defaults to False.
        wait_for_streaming: Wait for geometry loading on every capture instead of only the first.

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

    streaming_events = (
        '["AllLoadingFinished"]' if wait_for_streaming else '["AllLoadingFinished", "OnlyOnFirstRequest"]'
    )

    def product_block(product: OVRTXRenderProduct) -> str:
        tiled_width = product.num_cols * render_data.width
        tiled_height = product.num_rows * render_data.height
        return f'''def RenderProduct "{Sdf.Path(product.path).name}" (
        prepend apiSchemas = ["OmniRtxSettingsCommonAdvancedAPI_1"]
    ) {{
        rel camera = [<{render_data.products[0].camera_paths[0]}>]
        uint[] deviceIds = [{device_id}]
        {bg_type_line}
        {render_mode_block}
        token[] omni:rtx:waitForEvents = {streaming_events}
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
    if not spec.cfg.render_settings:
        return layer
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().ImportFromString(layer)
    for product in render_data.products:
        prim = stage.GetPrimAtPath(product.path)
        for name, (type_name, value) in spec.cfg.render_settings.items():
            if name in (RTX_RENDER_MODE_ATTR, RTX_MINIMAL_MODE_ATTR):
                continue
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
