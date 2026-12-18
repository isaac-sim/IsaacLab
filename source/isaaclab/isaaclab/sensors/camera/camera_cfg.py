# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from dataclasses import MISSING, field
from typing import TYPE_CHECKING, Any, Literal

from ...renderers import RendererCfg
from ...sim import FisheyeCameraCfg, PinholeCameraCfg
from ...utils import configclass
from ..sensor_base_cfg import SensorBaseCfg
from .camera_isp import CameraISPMode

if TYPE_CHECKING:
    from ...utils.tensor_processors import TensorProcessorCfg
    from .camera import Camera

# Default values for the RTX-flavored fields kept on :class:`CameraCfg` for
# backward compatibility. These mirror the defaults on
# :class:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg`.
_DEPRECATED_RENDERER_FIELD_DEFAULTS: dict = {
    "semantic_filter": "*:*",
    "colorize_semantic_segmentation": True,
    "colorize_instance_id_segmentation": True,
    "colorize_instance_segmentation": True,
    "semantic_segmentation_mapping": {},
    "depth_clipping_behavior": "none",
}


@configclass
class ExposureCfg:
    """Camera exposure.

    Isaac RTX and OVRTX apply the exposure authored on the camera prim to every color output. Newton renderers
    scale scene-authored dome and distant lights by RTX's default exposure (1/1250), or not at all when the camera
    prim has neutral exposure, and read no other authored exposure. They never scale their own fallback light. Color
    cameras sharing a Newton renderer need one exposure.
    """

    mode: Literal["default", "neutral"] = "default"
    """Exposure behavior. Defaults to ``"default"``.

    - ``"default"``: keep the exposure authored on the camera prim, or the renderer's own default. Newton renderers
      apply RTX's default exposure to scene-authored lights unless the prim is already neutral.
    - ``"neutral"``: disable automatic exposure and author unit exposure on the camera prims, so color outputs keep
      the scene's linear radiance. Image processors that apply their own exposure, such as PPISP, require it.
    """


@configclass
class CameraCfg(SensorBaseCfg):
    """Configuration for a camera sensor."""

    @configclass
    class OffsetCfg:
        """The offset pose of the sensor's frame from the sensor's parent frame."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation w.r.t. the parent frame. Defaults to (0.0, 0.0, 0.0)."""

        rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
        """Quaternion rotation (x, y, z, w) w.r.t. the parent frame. Defaults to (0.0, 0.0, 0.0, 1.0)."""

        convention: Literal["opengl", "ros", "world"] = "ros"
        """The convention in which the frame offset is applied. Defaults to "ros".

        - ``"opengl"`` - forward axis: ``-Z`` - up axis: ``+Y`` - Offset is applied in the OpenGL (Usd.Camera)
          convention.
        - ``"ros"``    - forward axis: ``+Z`` - up axis: ``-Y`` - Offset is applied in the ROS convention.
        - ``"world"``  - forward axis: ``+X`` - up axis: ``+Z`` - Offset is applied in the World Frame convention.

        """

    class_type: type[Camera] | str = "{DIR}.camera:Camera"

    offset: OffsetCfg = OffsetCfg()
    """The offset pose of the sensor's frame from the sensor's parent frame. Defaults to identity.

    .. note::
        The parent frame is the frame the sensor attaches to. For example, the parent frame of a
        camera at path ``/World/envs/env_0/Robot/Camera`` is ``/World/envs/env_0/Robot``.
    """

    spawn: PinholeCameraCfg | FisheyeCameraCfg | None = MISSING
    """Spawn configuration for the asset.

    If None, then the prim is not spawned by the asset. Instead, it is assumed that the
    asset is already present in the scene.
    """

    depth_clipping_behavior: Literal["max", "zero", "none"] = "none"
    """Clipping behavior for the camera for values exceed the maximum value. Defaults to "none".

    - ``"max"``: Values are clipped to the maximum value.
    - ``"zero"``: Values are clipped to zero.
    - ``"none``: No clipping is applied. Values will be returned as ``inf``.

    .. deprecated:: 4.6.22
        This field is RTX-specific. Set
        :attr:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg.depth_clipping_behavior`
        on :attr:`renderer_cfg` instead.
    """

    render_on_demand: bool = False
    """Whether the camera renders only when its data is read, even when the scene updates its sensors eagerly.

    Defaults to False. A visualizer's viewer camera sets it, so that it renders only while its view is shown.
    """

    data_types: list[str] = ["rgb"]
    """List of sensor names/types to enable for the camera. Defaults to ["rgb"].

    Please refer to the :class:`Camera` class for a list of available data types.
    """

    width: int = MISSING
    """Width of the image in pixels."""

    height: int = MISSING
    """Height of the image in pixels."""

    render_settings: dict[str, tuple[str, Any]] = dict()
    """Per-camera settings consumed by the renderer engine, as ``{name: (type_name, value)}``.

    The selected renderer defines the supported setting names, type names, and values.
    These settings apply to this camera without changing the shared renderer configuration.
    See the renderer's documentation for supported settings and configuration helpers.
    """

    update_latest_camera_pose: bool = False
    """Whether to update the latest camera pose when fetching the camera's data. Defaults to False.

    If True, the latest camera pose is updated in the camera's data which will slow down performance
    due to the use of :class:`FrameView`.
    If False, the pose is read at initialization and the first capture after a reset, including
    changes made by reset events. Explicit pose setters take effect immediately and are preserved
    at that capture. Parent motion between resets is not tracked in the camera data.
    """

    semantic_filter: str | list[str] = "*:*"
    """A string or a list specifying a semantic filter predicate. Defaults to ``"*:*"``.

    If a string, it should be a disjunctive normal form of (semantic type, labels). For examples:

    * ``"typeA : labelA & !labelB | labelC , typeB: labelA ; typeC: labelE"``:
      All prims with semantic type "typeA" and label "labelA" but not "labelB" or with label "labelC".
      Also, all prims with semantic type "typeB" and label "labelA", or with semantic type "typeC" and label "labelE".
    * ``"typeA : * ; * : labelA"``: All prims with semantic type "typeA" or with label "labelA"

    If a list of strings, each string should be a semantic type. The segmentation for prims with
    semantics of the specified types will be retrieved. For example, if the list is ["class"], only
    the segmentation for prims with semantics of type "class" will be retrieved.

    .. seealso::

        For more information on the semantics filter, see the documentation on `Replicator Semantics Schema Editor`_.

    .. _Replicator Semantics Schema Editor: https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/semantics_schema_editor.html#semantics-filtering

    .. deprecated:: 4.6.22
        This field is RTX-specific. Set
        :attr:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg.semantic_filter` on
        :attr:`renderer_cfg` instead.
    """

    colorize_semantic_segmentation: bool = True
    """Whether to colorize the semantic segmentation images. Defaults to True.

    If True, semantic segmentation is converted to an image where semantic IDs are mapped to colors
    and returned as a ``uint8`` 4-channel array. If False, the output is returned as a ``int32`` array.

    .. deprecated:: 4.6.22
        This field is RTX-specific. Set
        :attr:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg.colorize_semantic_segmentation`
        on :attr:`renderer_cfg` instead.
    """

    colorize_instance_id_segmentation: bool = True
    """Whether to colorize the instance ID segmentation images. Defaults to True.

    If True, instance id segmentation is converted to an image where instance IDs are mapped to colors.
    and returned as a ``uint8`` 4-channel array. If False, the output is returned as a ``int32`` array.

    .. deprecated:: 4.6.22
        This field is RTX-specific. Set
        :attr:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg.colorize_instance_id_segmentation`
        on :attr:`renderer_cfg` instead.
    """

    colorize_instance_segmentation: bool = True
    """Whether to colorize the instance ID segmentation images. Defaults to True.

    If True, instance segmentation is converted to an image where instance IDs are mapped to colors.
    and returned as a ``uint8`` 4-channel array. If False, the output is returned as a ``int32`` array.

    .. deprecated:: 4.6.22
        This field is RTX-specific. Set
        :attr:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg.colorize_instance_segmentation`
        on :attr:`renderer_cfg` instead.
    """

    semantic_segmentation_mapping: dict = {}
    """Dictionary mapping semantics to specific colours

    Eg.

    .. code-block:: python

        {
            "class:cube_1": (255, 36, 66, 255),
            "class:cube_2": (255, 184, 48, 255),
            "class:cube_3": (55, 255, 139, 255),
            "class:table": (255, 237, 218, 255),
            "class:ground": (100, 100, 100, 255),
            "class:robot": (61, 178, 255, 255),
        }

    .. deprecated:: 4.6.22
        This field is RTX-specific. Set
        :attr:`~isaaclab_isaacsim.renderers.IsaacRtxRendererCfg.semantic_segmentation_mapping`
        on :attr:`renderer_cfg` instead.
    """

    background_color: tuple[float, float, float] | None = None
    """Background color for the camera as normalized RGB floats ``(red, green, blue)`` in ``[0, 1]``.

    When set, pixels that miss all geometry are filled with this solid color.
    When ``None`` (the default), each backend uses its own default background.
    """

    renderer_cfg: RendererCfg = field(default_factory=RendererCfg)
    """Renderer configuration for camera sensor."""

    isp_cfg: Any | CameraISPMode | None = None
    """PPISP coefficients or discovery mode. Defaults to None (no PPISP).

    .. deprecated:: 3.2
        Add ``isaaclab_ppisp.PpispProcessorCfg(isp_cfg=...)`` to :attr:`tensor_processors` instead. Camera
        construction moves a non-None value there with a :class:`FutureWarning`.
    """

    tensor_processors: list[TensorProcessorCfg] = []
    """Processors that compute camera outputs from render outputs, run in order after each capture.
    Defaults to an empty list.

    Each ``func`` is a :class:`~isaaclab.utils.tensor_processors.TensorProcessor` class. See the camera sensor
    documentation for inputs, outputs, ``env_mask``, asynchronous rendering, and ``prepare_camera``.
    """

    exposure: ExposureCfg = ExposureCfg()
    """Camera exposure, authored on the camera prims before the scene is cloned and applied by Newton renderers to
    scene-authored lights. Defaults to the renderer's exposure."""

    def __post_init__(self):
        self._forward_deprecated_renderer_fields()

    def _forward_deprecated_renderer_fields(self) -> None:
        """Forward deprecated RTX-flavored fields onto :attr:`renderer_cfg`.

        Each deprecated field set to a non-default value emits a
        :class:`DeprecationWarning` and is copied onto ``self.renderer_cfg``
        when that cfg defines the same-named field.
        """
        renderer_type = getattr(self.renderer_cfg, "renderer_type", None)
        if renderer_type == "auto_rtx":
            # The launcher forwards these fields after choosing the concrete RTX runtime.
            return
        if renderer_type == "default":
            from ...utils.backend_utils import get_default_renderer_cfg

            self.renderer_cfg = get_default_renderer_cfg()
        # Forwarded by name: any same-named field on ``renderer_cfg`` will receive the value.
        for field_name, default in _DEPRECATED_RENDERER_FIELD_DEFAULTS.items():
            value = getattr(self, field_name)
            if value == default:
                continue
            warnings.warn(
                f"CameraCfg.{field_name} is deprecated and will be removed in a future release."
                f" Set this field on CameraCfg.renderer_cfg instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if hasattr(self.renderer_cfg, field_name):
                setattr(self.renderer_cfg, field_name, value)
            # Reset to default so re-runs of ``__post_init__`` (via ``SensorBase.__init__``'s
            # ``cfg.copy()``) don't re-forward and clobber a user-set ``renderer_cfg`` field.
            setattr(self, field_name, default)

    def validate_config(self) -> None:
        """Validate the form of the render settings, and the processors and data types against the renderer contract."""
        for name, setting in self.render_settings.items():
            if not (isinstance(setting, (tuple, list)) and len(setting) == 2 and isinstance(setting[0], str)):
                # a shell that strips the inner quotes of a command-line override leaves the pair as a string
                hint = (
                    " In a command-line override, quote the type name: \"...=['Int',100]\"."
                    if isinstance(setting, str)
                    else ""
                )
                raise ValueError(
                    f"Camera render setting {name!r} must be a pair of a USD type name and a value, such as"
                    f" ('Int', 100), not {setting!r}.{hint}"
                )
        for processor_cfg in self.tensor_processors:
            # Import strings become callable lazily; any other string fails only at the first capture.
            if not callable(processor_cfg.func):
                raise ValueError(
                    "Camera tensor processor func must be a TensorProcessor class or an import string"
                    f" 'module:Class', not {processor_cfg.func!r}."
                )
        if self.renderer_cfg is None:
            return
        supported_specs = self.renderer_cfg.supported_output_types()
        if supported_specs is None:
            return
        supported = {str(kind) for kind in supported_specs}
        produced: set[str] = set()
        for processor_cfg in self.tensor_processors:
            missing = sorted(set(processor_cfg.inputs) - produced - supported)
            if missing:
                name = getattr(processor_cfg.func, "__name__", str(processor_cfg.func))
                raise ValueError(
                    f"Camera tensor processor {name} reads {missing}, which no earlier processor produces and"
                    f" renderer {type(self.renderer_cfg).__name__} does not render. Order the processors so the"
                    " producer comes first, or select a renderer that supports the input."
                )
            produced.update(processor_cfg.outputs)
        unsupported = sorted(set(render_data_types(self)) - supported)
        if unsupported:
            raise ValueError(
                f"Renderer {type(self.renderer_cfg).__name__} only supports data types {sorted(supported)}, "
                f"but the camera is configured with unsupported types: {unsupported}. "
                "Choose supported data types or select a different renderer."
            )


def render_data_types(cfg: CameraCfg) -> list[str]:
    """Return the data types that no processor produces and the inputs that no earlier processor produces."""
    produced, inputs = set(), []
    for processor_cfg in cfg.tensor_processors:
        inputs += [name for name in processor_cfg.inputs if name not in produced]
        produced.update(processor_cfg.outputs)
    return list(dict.fromkeys([name for name in cfg.data_types if name not in produced] + inputs))
