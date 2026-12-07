# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from ..sim.simulation_cfg import BackendCfg
from ..utils import configclass
from .output_contract import RenderBufferKind, RenderBufferSpec

if TYPE_CHECKING:
    from ..cloner import ReplicateContext
    from ..sensors.camera.camera_cfg import CameraCfg
    from .base_renderer import BaseRenderer


@configclass
class RendererCfg(BackendCfg):
    """Configuration for a renderer."""

    class_type: type[BaseRenderer] | str | None = None
    """Renderer implementation class. Concrete configs must set this field."""

    renderer_type: str = "default"

    launcher_type: ClassVar[str | None] = None
    """The launcher that starts the runtime this renderer needs, as ``"module:Class"``, or None if none is needed."""

    cloning_contexts: tuple[type[ReplicateContext] | str, ...] = ()
    """Clone contexts that build this renderer's scene representation from the asset plan."""

    def supported_output_types(self) -> dict[RenderBufferKind, RenderBufferSpec] | None:
        """Return the camera output layouts supported by this renderer configuration.

        Concrete renderer configurations override this method when their output contract can be
        determined without importing or instantiating the renderer implementation. Returning
        ``None`` defers compatibility validation until the renderer is created.

        Returns:
            Mapping from supported output types to their buffer layouts, or ``None`` when the
            renderer is selected dynamically.
        """
        return None

    def validate_camera_config(self, camera: CameraCfg) -> None:
        """Validate camera outputs and processor inputs before allocating renderer resources.

        Args:
            camera: Camera using this renderer, including its ordered tensor processors.
        """
        from ..sensors.camera.camera_cfg import _render_data_types  # noqa: PLC0415

        supported_specs = self.supported_output_types()
        if supported_specs is None:
            return
        supported = {str(kind) for kind in supported_specs}
        produced: set[str] = set()
        for processor_cfg in camera.tensor_processors:
            missing = sorted(set(processor_cfg.inputs) - produced - supported)
            if missing:
                name = getattr(processor_cfg.func, "__name__", str(processor_cfg.func))
                raise ValueError(
                    f"Camera tensor processor {name} reads {missing}, which no earlier processor produces and"
                    f" renderer {type(self).__name__} does not render. Order the processors so the"
                    " producer comes first, or select a renderer that supports the input."
                )
            produced.update(processor_cfg.outputs)
        unsupported = sorted(set(_render_data_types(camera)) - supported)
        if unsupported:
            raise ValueError(
                f"Renderer {type(self).__name__} only supports data types {sorted(supported)}, "
                f"but the camera is configured with unsupported types: {unsupported}. "
                "Choose supported data types or select a different renderer."
            )
