# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backport of ``SensorCamera.RenderConfig.exposure`` from https://github.com/newton-physics/newton/pull/6059.

Remove this module once the pinned Newton provides the field. Until then it adds the field and applies it by
scaling the light radiance passed to the render kernel, which equals scaling lit radiance because shading is linear
in the lights. The scaled lights live in buffers allocated with the lights, so CUDA graphs replay the scaling.
"""

from __future__ import annotations

import dataclasses

import newton
import warp as wp
from newton._src.render.render_context import RenderContext

_BaseRenderConfig = newton.sensors.SensorCamera.RenderConfig


@wp.kernel(enable_backward=False)
def _expose_lights(
    colors: wp.array[wp.vec3f],
    ambient: wp.array[wp.vec3f],
    exposure: wp.float32,
    exposed_colors: wp.array[wp.vec3f],
    exposed_ambient: wp.array[wp.vec3f],
):
    i = wp.tid()
    if i < colors.shape[0]:
        exposed_colors[i] = colors[i] * exposure
    # Ambient lighting holds (sky radiance, ground radiance, up vector).
    if i < 2:
        exposed_ambient[i] = ambient[i] * exposure
    elif i == 2:
        exposed_ambient[i] = ambient[i]


@dataclasses.dataclass(unsafe_hash=True)
class RenderConfig(_BaseRenderConfig):
    """Newton's render config with the camera exposure of newton-physics/newton#6059."""

    exposure: float = 1.0
    """Linear scale from shaded radiance to the color and HDR outputs, like a camera's exposure."""


def _allocate_exposed_lights(context: RenderContext) -> None:
    context._exposed_ambient = wp.empty_like(context._ambient_lighting)
    lights = context._lights_color
    context._exposed_lights_color = None if lights is None else wp.empty_like(lights)


def _wrap(method, after):
    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        after(self)
        return result

    return wrapper


def _render(self: RenderContext, *args, config=None, **kwargs):
    exposure = getattr(config, "exposure", 1.0)
    if exposure == 1.0:
        return _base_render(self, *args, config=config, **kwargs)
    colors, ambient = self._lights_color, self._ambient_lighting
    wp.launch(
        _expose_lights,
        dim=max(self.light_count, 3),
        inputs=[colors, ambient, exposure, self._exposed_lights_color, self._exposed_ambient],
        device=self.device,
    )
    self._lights_color, self._ambient_lighting = self._exposed_lights_color, self._exposed_ambient
    try:
        # One cached kernel serves every exposure, as in Newton.
        return _base_render(self, *args, config=dataclasses.replace(config, exposure=1.0), **kwargs)
    finally:
        self._lights_color, self._ambient_lighting = colors, ambient


_base_render = RenderContext.render
if "exposure" not in {field.name for field in dataclasses.fields(_BaseRenderConfig)}:
    newton.sensors.SensorCamera.RenderConfig = RenderConfig
    RenderContext.__init__ = _wrap(RenderContext.__init__, _allocate_exposed_lights)
    RenderContext.create_default_light = _wrap(RenderContext.create_default_light, _allocate_exposed_lights)
    RenderContext.render = _render
