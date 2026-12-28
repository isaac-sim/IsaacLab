# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from ..sim.simulation_cfg import BackendCfg
from ..utils import configclass
from .output_contract import RenderBufferKind

if TYPE_CHECKING:
    from ..cloner import ReplicateContext
    from .base_renderer import BaseRenderer


@configclass
class RenderSettingsCfg:
    """Backend-specific settings for one camera, independent of the shared renderer."""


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

    render_settings_type: ClassVar[type[RenderSettingsCfg] | None] = None
    """Per-camera settings to construct when the camera supplies no overrides."""

    supported_outputs: ClassVar[tuple[RenderBufferKind, ...] | None] = None
    """Output kinds available before construction. Dynamic renderers defer validation until creation."""
