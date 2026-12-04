# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-dispatching FrameView.

``FrameView(path, device=...)`` automatically selects the right backend:
- OVPhysX: :class:`~isaaclab_ov.sim.views.OvPhysxFrameView`
- Newton: :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`
"""

from __future__ import annotations

from ...utils.backend_utils import FactoryBase
from .base_frame_view import BaseFrameView


class FrameView(FactoryBase, BaseFrameView):
    """FrameView that dispatches to the active physics backend.

    Callers use ``FrameView(prim_path, device=device)`` and get the
    correct implementation automatically:

    - **OVPhysX**: :class:`~isaaclab_ov.sim.views.OvPhysxFrameView`
      (Warp-native, reads body poses via an OVPhysX ``RIGID_BODY_POSE``
      tensor binding).
    - **Newton**: :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`
      (Warp-native, reads ``body_q`` from the Newton state).
    """

    _backend_class_names = {
        "ovphysx": "OvPhysxFrameView",
        "newton": "NewtonSiteFrameView",
    }

    @classmethod
    def _get_backend(cls, *args, **kwargs) -> str:
        from ..simulation_context import SimulationContext  # noqa: PLC0415

        ctx = SimulationContext.instance()
        if ctx is None:
            raise RuntimeError("FrameView requires an active SimulationContext.")
        return ctx.backend_manager.backend_name

    def __new__(cls, *args, **kwargs) -> BaseFrameView:
        """Create a new FrameView for the active physics backend."""
        return super().__new__(cls, *args, **kwargs)
