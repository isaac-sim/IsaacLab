# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-dispatching FrameView.

``FrameView(path, device=...)`` automatically selects the right backend:
- OVPhysX: :class:`~isaaclab_ov.sim.views.OvPhysxFrameView`
- Newton: :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`
- No simulation: :class:`~isaaclab.sim.views.UsdFrameView`
"""

from __future__ import annotations

from pxr import Usd

from ...utils.backend_utils import FactoryBase
from .base_frame_view import BaseFrameView
from .usd_frame_view import UsdFrameView


class FrameView(FactoryBase, BaseFrameView):
    """FrameView that dispatches to the active physics backend.

    Callers use ``FrameView(prim_path, device=device)`` and get the
    correct implementation automatically:

    - **OVPhysX**: :class:`~isaaclab_ov.sim.views.OvPhysxFrameView`
      (Warp-native, reads body poses via an OVPhysX ``RIGID_BODY_POSE``
      tensor binding).
    - **Newton**: :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`
      (Warp-native, reads ``body_q`` from the Newton state).
    - **No simulation**: :class:`~isaaclab.sim.views.UsdFrameView` (reads the USD stage).
    """

    _backend_class_names = {
        "ovphysx": "OvPhysxFrameView",
        "newton": "NewtonSiteFrameView",
    }

    @classmethod
    def _get_backend(cls, *args, stage: Usd.Stage | None = None, **kwargs) -> str:
        from ..simulation_context import SimulationContext  # noqa: PLC0415

        if stage is None:
            stage = next((arg for arg in args if isinstance(arg, Usd.Stage)), None)
        ctx = SimulationContext.from_stage(stage)
        if ctx is None:
            return "usd"
        return ctx.backend_manager.backend_name

    def __new__(cls, *args, **kwargs) -> BaseFrameView:
        """Create a new FrameView for the active physics backend."""
        return super().__new__(cls, *args, **kwargs)


FrameView.register("usd", UsdFrameView)
