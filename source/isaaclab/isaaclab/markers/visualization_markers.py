# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend-agnostic facade for coordinating groups of visual markers.

The :class:`VisualizationMarkers` class is used to create a group of visual
markers and visualize them through the active renderers and visualizers. The marker
prototypes are configured with :class:`VisualizationMarkersCfg`, and individual
marker instances can be updated by passing prototype indices and their
translations, orientations, and scales.
"""

from __future__ import annotations

import numpy as np
import torch

from .. import sim as sim_utils
from ..utils import to_dict
from .visualization_markers_cfg import VisualizationMarkersCfg


class VisualizationMarkers:
    """Coordinate groups of visual markers across active visualizer backends.

    This class allows visualization of different UI markers in the scene, such
    as points, frames, arrows, and shapes. Marker prototypes are reusable
    templates that define variations of objects to visualize. For example, a
    sphere marker prototype can be used to create many sphere marker instances
    at different locations.

    The active viewers share one marker group. Each prototype takes its name from the key in the
    :attr:`VisualizationMarkersCfg.markers` dictionary, and prototype indices
    are based on the dictionary order. For example, if the dictionary has two
    markers, ``"marker1"`` and ``"marker2"``, their prototype indices are 0
    and 1 respectively. These indices can be passed to :meth:`visualize` as a
    list or array of integers.

    Switching between marker prototypes is possible by calling
    :meth:`visualize` with the corresponding prototype indices. The marker
    transforms are updated only for the arguments that are provided; omitted
    translations, orientations, scales, or marker indices are left unchanged
    when the instance count stays the same.

    Usage:
        The following snippet creates 24 sphere markers at random translations.
        The first 12 markers use the first prototype and the rest use the
        second prototype.

        .. code-block:: python

            import numpy as np

            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            cfg = VisualizationMarkersCfg(
                prim_path="/World/Visuals/testMarkers",
                markers={
                    "marker1": sim_utils.SphereCfg(
                        radius=1.0,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                    ),
                    "marker2": sim_utils.SphereCfg(
                        radius=1.0,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
                    ),
                },
            )

            marker = VisualizationMarkers(cfg)
            marker_translations = np.random.uniform(-1.0, 1.0, (24, 3))

            # This creates 24 markers using the first prototype because marker
            # indices are not given.
            marker.visualize(translations=marker_translations)

            # 0 -> marker1, 1 -> marker2. Since translations are omitted here,
            # only the marker prototypes are changed.
            marker_indices = [0] * 12 + [1] * 12
            marker.visualize(marker_indices=marker_indices)

            # Update both marker prototypes and translations.
            marker.visualize(marker_indices=marker_indices, translations=marker_translations)

    The public API intentionally remains the historical marker API:
    :meth:`set_visibility`, :meth:`is_visible`, and :meth:`visualize`. Backend
    details are delegated to the Newton marker implementation.
    """

    def __init__(self, cfg: VisualizationMarkersCfg):
        """Initialize the marker group when the simulation has a consumer.

        Args:
            cfg: The configuration for the markers.

        Raises:
            ValueError: When no markers are provided in the :obj:`cfg`.
        """
        if len(cfg.markers) == 0:
            raise ValueError(f"The `cfg.markers` cannot be empty. Received: {cfg.markers}")

        self.cfg = cfg
        self.prim_path = cfg.prim_path
        self._is_visible = True
        self._backend = None
        self._sim = sim_utils.SimulationContext.from_stage()
        self._ensure_backend()

    def __str__(self) -> str:
        """Return a string representation of the marker group."""
        msg = f"VisualizationMarkers(prim_path={self.prim_path})"
        msg += f"\n\tCount: {self.count}"
        msg += f"\n\tNumber of prototypes: {self.num_prototypes}"
        msg += "\n\tMarkers Prototypes:"
        for index, (name, marker) in enumerate(self.cfg.markers.items()):
            msg += f"\n\t\t[Index: {index}]: {name}: {to_dict(marker)}"
        return msg

    @property
    def num_prototypes(self) -> int:
        """The number of marker prototypes available."""
        return len(self.cfg.markers)

    @property
    def count(self) -> int:
        """The total number of marker instances."""
        return self.num_prototypes if self._backend is None else self._backend.count

    def set_visibility(self, visible: bool):
        """Set visibility even if a viewer attaches later."""
        if self._backend is None:
            self._is_visible = visible
        else:
            self._backend.set_visibility(visible)

    def is_visible(self) -> bool:
        """Return whether the marker group is visible."""
        return self._is_visible if self._backend is None else self._backend.is_visible()

    def visualize(
        self,
        translations: np.ndarray | torch.Tensor | None = None,
        orientations: np.ndarray | torch.Tensor | None = None,
        scales: np.ndarray | torch.Tensor | None = None,
        marker_indices: list[int] | np.ndarray | torch.Tensor | None = None,
        environment_ids: list[int] | np.ndarray | torch.Tensor | None = None,
    ):
        """Update the shared marker group.

        .. note::
            If the markers are hidden or no marker backend has been initialized, the function
            returns without validating inputs or updating marker state. A renderer or visualizer
            can request a backend later; initialization is checked on each call.

        Whenever updating the markers, the input arrays must have the same
        number of elements in the first dimension. Backends generally require
        all per-marker arrays to describe the same number of marker instances.

        The function supports dynamic updates of the marker count. For example,
        if you have 24 points to visualize, you can pass 24 translations,
        orientations, and scales. If you later want to visualize only 12
        points, you can pass arrays with 12 rows and the backends will update
        the number of marker instances.

        The function also updates marker prototypes based on prototype indices.
        For instance, if there are two marker prototypes and you pass marker
        indices ``[0, 1, 0, 1]``, the first and third markers use the first
        prototype and the second and fourth markers use the second prototype.

        Inputs are normalized to tensors on the simulation's configured device.

        .. caution::
            This function updates all markers instanced from the prototypes. If
            you want to update only a subset of markers, handle the indexing
            externally and pass complete arrays to this function.

        Args:
            translations: Translations w.r.t. parent prim frame. Shape is
                (M, 3). Defaults to None, which means left unchanged.
            orientations: Quaternion orientations (x, y, z, w) w.r.t. parent
                prim frame. Shape is (M, 4). Defaults to None, which means left
                unchanged.
            scales: Scale applied before any rotation is applied. Shape is
                (M, 3). Defaults to None, which means left unchanged.
            marker_indices: Decides which marker prototype to visualize. Shape
                is (M). Defaults to None, which means left unchanged provided
                that the total number of markers is the same as the previous
                call. If the number of markers is different, the function will
                update the number of markers.
            environment_ids: Optional per-instance indices of shape (M). Retained for callers that pass
                explicit IDs. Viewers currently infer environments from the batch layout.

        Raises:
            ValueError: When input arrays do not follow the expected shapes.
            ValueError: When the function is called with all None arguments.
        """
        self._ensure_backend()
        # If no backend consumes markers (e.g. headless) or markers are hidden, do not spend
        # time normalizing or dispatching marker state.
        if self._backend is None or not self._backend.is_visible():
            return

        norm_translations = self._to_tensor(translations, expected_width=3, name="translations")
        norm_orientations = self._to_tensor(orientations, expected_width=4, name="orientations")
        norm_scales = self._to_tensor(scales, expected_width=3, name="scales")
        norm_marker_indices = None
        if marker_indices is not None:
            norm_marker_indices = torch.as_tensor(marker_indices, dtype=torch.int32, device=self._device).detach()
            if norm_marker_indices.ndim != 1:
                raise ValueError(f"Expected marker_indices of shape (M,), got {norm_marker_indices.shape}.")
        marker_values = (norm_translations, norm_orientations, norm_scales, norm_marker_indices)
        marker_counts = {value.shape[0] for value in marker_values if value is not None}
        if len(marker_counts) > 1:
            raise ValueError(f"Expected all marker inputs to have the same length. Received: {sorted(marker_counts)}.")
        num_markers = next(iter(marker_counts), 0)

        needs_indices = self._backend.marker_indices is None or num_markers != self.count
        if norm_marker_indices is None and num_markers and needs_indices:
            norm_marker_indices = torch.zeros(num_markers, dtype=torch.int32, device=self._device)
        if not marker_counts and environment_ids is None:
            raise ValueError("Number of markers cannot be zero! Hint: The function was called with no inputs?")
        if environment_ids is not None:
            shape = np.shape(environment_ids) if isinstance(environment_ids, list) else environment_ids.shape
            if tuple(shape) != (num_markers or self.count,):
                raise ValueError("Expected `environment_ids` to contain one index per marker.")

        self._backend.visualize(norm_translations, norm_orientations, norm_scales, norm_marker_indices)

    def __del__(self):
        if getattr(self, "_backend", None) is not None:
            self._backend.close()

    def _ensure_backend(self) -> None:
        if self._backend is not None:
            return
        if self._sim is None:  # The markers were created before their simulation
            self._sim = sim_utils.SimulationContext.from_stage()
        sim = self._sim
        if sim is None or not (
            sim.vis_marker_registry.has_consumers
            or any(viz.supports_markers() and viz.cfg.enable_markers for viz in sim.visualizers)
        ):
            return
        from isaaclab_visualizers.newton.newton_visualization_markers import NewtonVisualizationMarkers

        self._device = torch.device(sim.device)
        self._backend = NewtonVisualizationMarkers(self.cfg, registry=sim.vis_marker_registry, visible=self._is_visible)

    def _to_tensor(
        self,
        value: np.ndarray | torch.Tensor | None,
        expected_width: int,
        name: str,
    ) -> torch.Tensor | None:
        if value is None:
            return None
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self._device).detach()
        if tensor.ndim != 2 or tensor.shape[1] != expected_width:
            raise ValueError(f"Expected `{name}` to have shape (M, {expected_width}). Received: {tuple(tensor.shape)}.")
        return tensor
