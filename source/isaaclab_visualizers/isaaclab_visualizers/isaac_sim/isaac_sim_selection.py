# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Isaac Sim viewer's Selection API section, laid out like the Newton viewer's Selection API panel.

Newton's panel builds a ``newton.selection.ArticulationView`` from the Newton model. This one reads Isaac Lab's
articulations instead, so it works with every physics backend: a name pattern picks scene articulations, joint and
link filters narrow them, and one attribute of ``asset.data`` is shown for one world with its statistics. The
attributes are Isaac Lab's names for the ones Newton's panel offers.

The page is described on the host's thread, so values are copied to the host on Isaac Lab's thread by :meth:`sample`
and the page only reads that copy.
"""

from __future__ import annotations

import fnmatch
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

ATTRIBUTES = ("joint_pos", "joint_vel", "applied_torque", "body_link_pose_w", "body_link_vel_w")
"""Attributes of ``asset.data`` the panel can show; Newton's ``joint_q``, ``joint_qd``, ``joint_f``, ``body_q`` and
``body_qd``."""

_RANGES = {"joint_pos": (-math.pi, math.pi), "joint_vel": (-10.0, 10.0), "applied_torque": (-100.0, 100.0)}
"""Fixed bar ranges, as in Newton's panel; other attributes use the range of their values."""

_SAMPLE_PERIOD = 0.25
"""Seconds between two copies of the shown values."""


def _match(names: list[str], include: str, exclude: str) -> list[int]:
    """Indices of ``names`` that match a comma-separated include pattern list and none of the exclude list."""

    def patterns(text: str) -> list[str]:
        return [p.strip() for p in text.split(",") if p.strip()]

    keep, drop = patterns(include), patterns(exclude)
    return [
        i
        for i, name in enumerate(names)
        if (not keep or any(fnmatch.fnmatchcase(name, p) for p in keep))
        and not any(fnmatch.fnmatchcase(name, p) for p in drop)
    ]


@dataclass
class _View:
    """One matched articulation with its selected joints and links."""

    name: str
    asset: Any
    joints: list[int]
    links: list[int]


class ArticulationSelector:
    """Select articulations, joints and links by name and show one attribute, like Newton's Selection API panel.

    Args:
        articulations: The scene's articulations by name; a live mapping, read when a view is created.
        num_envs: Number of environments, which Newton's panel calls worlds.
    """

    def __init__(self, articulations: Mapping[str, Any], num_envs: int):
        self._articulations = articulations
        self._num_envs = num_envs
        self.pattern = "*"
        self.include_joints = self.exclude_joints = ""
        self.include_links = self.exclude_links = ""
        self.attribute = ATTRIBUTES[0]
        self.show_values = False
        self.world = 0
        self.asset_index = 0
        self.error = ""
        self._views: list[_View] | None = None
        self._values: np.ndarray | None = None
        self._shape: tuple[int, ...] = ()
        self._sampled = 0.0

    # Isaac Lab's thread.

    def create_view(self) -> None:
        """Match the pattern and filters against the scene's articulations."""
        self.error, self._views, self._values, self.asset_index = "", None, None, 0
        names = [name for name in self._articulations if fnmatch.fnmatchcase(name, self.pattern or "*")]
        if not names:
            self.error = f"No articulation matches {self.pattern!r}; the scene has {sorted(self._articulations)}."
            return
        self._views = [
            _View(
                name,
                asset := self._articulations[name],
                _match(list(asset.joint_names), self.include_joints, self.exclude_joints),
                _match(list(asset.body_names), self.include_links, self.exclude_links),
            )
            for name in names
        ]

    def sample(self) -> None:
        """Copy the shown attribute to the host, at most every :data:`_SAMPLE_PERIOD` seconds."""
        view = self._view()
        if not (self.show_values and view):
            return
        now = time.monotonic()
        if now - self._sampled < _SAMPLE_PERIOD:
            return
        self._sampled = now
        try:
            data = getattr(view.asset.data, self.attribute)
            data = getattr(data, "torch", data)
            ids = view.links if self.attribute.startswith("body_") else view.joints
            self._values = data[self.world][ids].detach().cpu().numpy()
            self._shape = (data.shape[0], *self._values.shape)
        except Exception as exc:  # an attribute the backend does not provide
            self._values = None
            self.error = f"Error getting attribute: {exc}"

    def apply(self, field: str, value: Any) -> None:
        """Apply one edit of the panel."""
        if field in ("pattern", "include_joints", "exclude_joints", "include_links", "exclude_links"):
            setattr(self, field, str(value))
        elif field == "create":
            self.create_view()
        elif field == "attribute" and value in ATTRIBUTES:
            self.attribute, self._values, self.error = str(value), None, ""
        elif field == "show_values":
            self.show_values = bool(value)
        elif field == "world":
            self.world = max(0, min(int(value), self._num_envs - 1))
        elif field == "asset" and self._views:
            self.asset_index = next((i for i, v in enumerate(self._views) if v.name == value), 0)
            self._values = None
        else:
            return
        self._sampled = 0.0  # show the new selection on the next sample

    def _view(self) -> _View | None:
        return self._views[min(self.asset_index, len(self._views) - 1)] if self._views else None

    # Host thread.

    def controls(self) -> list[dict[str, Any]]:
        """The section's controls, in the order and with the labels of Newton's panel."""
        controls: list[dict[str, Any]] = []
        if self.error:
            controls.append({"type": "error", "label": f"Error: {self.error}"})
        controls += [
            _string(
                "pattern", "Articulation Pattern", self.pattern, "Scene articulation names, with * and ? wildcards"
            ),
            {"type": "heading", "label": "Joint Filters (optional)"},
            _string("include_joints", "Include", self.include_joints, "Joint names to keep, comma separated"),
            _string("exclude_joints", "Exclude", self.exclude_joints, "Joint names to drop, comma separated"),
            {"type": "heading", "label": "Link Filters (optional)"},
            _string("include_links", "Include", self.include_links, "Link names to keep, comma separated"),
            _string("exclude_links", "Exclude", self.exclude_links, "Link names to drop, comma separated"),
            {"id": "select.create", "type": "button", "label": "Create Articulation View"},
        ]
        view = self._view()
        if view is None:
            return controls
        views = self._views

        def same(values: list[Any]) -> str:
            return str(values[0]) if len(set(values)) == 1 else "varies"

        fixed = [bool(v.asset.is_fixed_base) for v in views]
        controls += [
            {"type": "separator"},
            {"type": "text", "label": f"Count: {len(views) * self._num_envs}"},
            {"type": "text", "label": f"Joints: {same([len(v.joints) for v in views])}"},
            {"type": "text", "label": f"Links: {same([len(v.links) for v in views])}"},
            {"type": "text", "label": f"DOFs: {same([len(v.joints) + (0 if f else 6) for v, f in zip(views, fixed)])}"},
            {"type": "text", "label": f"Fixed base: {same(fixed)}"},
            {"type": "text", "label": f"Floating base: {same([not f for f in fixed])}"},
        ]
        if len(views) > 1:  # Newton's view spans articulations of one kind; Isaac Lab's can differ, so pick one.
            controls.append(
                {
                    "id": "select.asset",
                    "type": "select",
                    "label": "Articulation",
                    "value": view.name,
                    "options": [v.name for v in views],
                }
            )
        attribute = {"type": "select", "label": "Attribute", "value": self.attribute, "options": list(ATTRIBUTES)}
        controls += [
            {"id": "select.attribute", **attribute},
            {"id": "select.show_values", "type": "bool", "label": "Show Values", "value": self.show_values},
        ]
        if self.show_values:
            controls += self._values_controls(view)
        return controls

    def _values_controls(self, view: _View) -> list[dict[str, Any]]:
        values = self._values
        if values is None:
            return [{"type": "info", "label": "Reading values..."}]
        controls: list[dict[str, Any]] = [
            {"type": "separator"},
            {"type": "text", "label": f"Attribute: {self.attribute}"},
            {"type": "text", "label": f"Shape: {self._shape}"},
            {"type": "text", "label": f"Dtype: {values.dtype}"},
        ]
        if self._num_envs > 1:
            controls.append(
                {
                    "id": "select.world",
                    "type": "slider",
                    "label": f"World {self.world} / {self._num_envs}",
                    "value": self.world,
                    "min": 0,
                    "max": self._num_envs - 1,
                    "step": 1,
                }
            )
        by_link = self.attribute.startswith("body_")
        names = view.asset.body_names if by_link else view.asset.joint_names
        low, high = _RANGES.get(self.attribute) or _padded_range(values)
        rows = [
            {"label": names[i], "value": value.tolist() if value.ndim else float(value)}
            for i, value in zip(view.links if by_link else view.joints, values)
        ]
        controls.append({"type": "values", "label": "Values:", "rows": rows, "min": low, "max": high})
        if values.size:
            controls.append({"type": "text", "label": f"Statistics for World {self.world}:"})
            stats = [("Min", values.min()), ("Max", values.max()), ("Mean", values.mean())]
            if values.size > 1:
                stats.append(("Std", values.std()))
            controls += [{"type": "text", "label": f"  {name}: {value:.6f}"} for name, value in stats]
        return controls


def _string(field: str, label: str, value: str, tip: str) -> dict[str, Any]:
    return {"id": f"select.{field}", "type": "string", "label": label, "value": value, "tip": tip}


def _padded_range(values: np.ndarray) -> tuple[float, float]:
    """The values' range with 20% padding, or +-1 around a constant, as Newton's panel sets its sliders."""
    if not values.size:
        return -1.0, 1.0
    low, high = float(values.min()), float(values.max())
    pad = (high - low) * 0.2 if high - low >= 1e-6 else 1.0
    return low - pad, high + pad
