# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Isaac Sim viewer's Selection API section, a port of the Newton viewer's Selection API panel.

Newton's panel builds a ``newton.selection.ArticulationView`` from the Newton model. This one reads Isaac Lab's own
articulations instead, so it works with every physics backend: a name pattern picks scene articulations, joint and link
filters narrow them, and the chosen attribute of ``asset.data`` is shown for one environment with its statistics.

The page is described on the host's thread, so values are copied to the host on Isaac Lab's thread by :meth:`sample`
and the page only reads that copy.
"""

from __future__ import annotations

import fnmatch
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

ATTRIBUTES = (
    "joint_pos",
    "joint_vel",
    "applied_torque",
    "joint_pos_target",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)
"""Attributes of ``asset.data`` the selector can show, by joint or by link."""

_SAMPLE_PERIOD = 0.25
"""Seconds between two copies of the shown values."""


def _names(names: list[str], include: str, exclude: str) -> list[int]:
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


class _View:
    """One matched articulation with its joint and link selection."""

    def __init__(self, name: str, asset: Any, joints: list[int], links: list[int]):
        self.name, self.asset, self.joints, self.links = name, asset, joints, links


class ArticulationSelector:
    """Build articulation views from a pattern and show one attribute, as Newton's Selection API panel does.

    Args:
        articulations: The scene's articulations by name; a live mapping, read when a view is created.
        num_envs: Number of environments.
    """

    def __init__(self, articulations: Mapping[str, Any], num_envs: int):
        self._articulations = articulations
        self._num_envs = num_envs
        self.pattern = "*"
        self.include_joints = self.exclude_joints = ""
        self.include_links = self.exclude_links = ""
        self.attribute = ATTRIBUTES[0]
        self.show_values = False
        self.env = 0
        self.asset_index = 0
        self.error = ""
        self._views: list[_View] | None = None
        self._values: np.ndarray | None = None
        self._sampled = 0.0

    # Isaac Lab's thread.

    def create_view(self) -> None:
        """Match the pattern and filters against the scene's articulations."""
        self.error, self._views, self._values, self.asset_index = "", None, None, 0
        names = [name for name in self._articulations if fnmatch.fnmatchcase(name, self.pattern or "*")]
        if not names:
            self.error = f"No articulation matches {self.pattern!r}; the scene has {sorted(self._articulations)}."
            return
        views = []
        for name in names:
            asset = self._articulations[name]
            joints = _names(list(asset.joint_names), self.include_joints, self.exclude_joints)
            links = _names(list(asset.body_names), self.include_links, self.exclude_links)
            views.append(_View(name, asset, joints, links))
        self._views = views

    def sample(self) -> None:
        """Copy the shown attribute to the host, at most every :data:`_SAMPLE_PERIOD` seconds."""
        if not (self.show_values and self._views):
            return
        now = time.monotonic()
        if now - self._sampled < _SAMPLE_PERIOD:
            return
        self._sampled = now
        view = self._views[min(self.asset_index, len(self._views) - 1)]
        try:
            data = getattr(view.asset.data, self.attribute)
            values = getattr(data, "torch", data)[self.env]
            ids = view.links if self.attribute.startswith("body_") else view.joints
            self._values = values[ids].detach().cpu().numpy()
        except Exception as exc:  # an attribute the backend does not provide
            self._values = None
            self.error = f"Error getting {self.attribute}: {exc}"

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
        elif field == "env":
            self.env = max(0, min(int(value), self._num_envs - 1))
        elif field == "asset" and self._views:
            self.asset_index = next((i for i, v in enumerate(self._views) if v.name == value), 0)
        else:
            return
        self._sampled = 0.0  # show the new selection on the next sample

    # Host thread.

    def controls(self) -> list[dict[str, Any]]:
        """The section's controls, like Newton's panel."""
        key = "select"
        controls: list[dict[str, Any]] = []
        if self.error:
            controls.append({"type": "error", "label": f"Error: {self.error}"})
        controls += [
            {
                "id": f"{key}.pattern",
                "type": "string",
                "label": "Articulation Pattern",
                "value": self.pattern,
                "tip": "Scene articulation names to select, with * and ? wildcards",
            },
            {"type": "heading", "label": "Joint Filters (optional)"},
            self._filter("include_joints", "Include", "Joint names to keep, comma separated, with wildcards"),
            self._filter("exclude_joints", "Exclude", "Joint names to drop, comma separated, with wildcards"),
            {"type": "heading", "label": "Link Filters (optional)"},
            self._filter("include_links", "Include", "Link names to keep, comma separated, with wildcards"),
            self._filter("exclude_links", "Exclude", "Link names to drop, comma separated, with wildcards"),
            {
                "id": f"{key}.create",
                "type": "button",
                "label": "Create Articulation View",
                "tip": "Select the articulations, joints and links that match",
            },
        ]
        views = self._views
        if not views:
            return controls
        view = views[min(self.asset_index, len(views) - 1)]

        def same(values: list[Any]) -> str:
            return str(values[0]) if len(set(values)) == 1 else "varies"

        controls += [
            {"type": "heading", "label": "Articulation View"},
            {"type": "text", "label": f"Articulations: {', '.join(v.name for v in views)}"},
            {"type": "text", "label": f"Count: {len(views) * self._num_envs}"},
            {"type": "text", "label": f"Joints: {same([len(v.joints) for v in views])}"},
            {"type": "text", "label": f"Links: {same([len(v.links) for v in views])}"},
            {"type": "text", "label": f"Fixed base: {same([bool(v.asset.is_fixed_base) for v in views])}"},
        ]
        if len(views) > 1:
            controls.append(
                {
                    "id": f"{key}.asset",
                    "type": "select",
                    "label": "Articulation",
                    "value": view.name,
                    "options": [v.name for v in views],
                    "tip": "Articulation whose values are shown",
                }
            )
        controls += [
            {
                "id": f"{key}.attribute",
                "type": "select",
                "label": "Attribute",
                "value": self.attribute,
                "options": list(ATTRIBUTES),
                "tip": "Attribute of the articulation's data to show",
            },
            {
                "id": f"{key}.show_values",
                "type": "bool",
                "label": "Show Values",
                "value": self.show_values,
                "tip": "Show the attribute's values for one environment",
            },
        ]
        if not self.show_values:
            return controls
        controls.append(
            {
                "id": f"{key}.env",
                "type": "int",
                "label": "Environment",
                "value": self.env,
                "min": 0,
                "max": self._num_envs - 1,
                "tip": f"Environment whose values are shown, of {self._num_envs}",
            }
        )
        values = self._values
        if values is None:
            controls.append({"type": "info", "label": "Reading values..."})
            return controls
        by_link = self.attribute.startswith("body_")
        names = view.asset.body_names if by_link else view.asset.joint_names
        ids = view.links if by_link else view.joints
        controls.append({"type": "text", "label": f"Shape: {tuple(values.shape)}"})
        for i, value in zip(ids, values):
            shown = np.array2string(np.asarray(value), precision=4, suppress_small=True, separator=", ")
            controls.append({"type": "text", "label": f"{names[i]}: {shown}", "tip": names[i]})
        if values.size:
            stats = f"Min {values.min():.4f}  Max {values.max():.4f}  Mean {values.mean():.4f}"
            if values.size > 1:
                stats += f"  Std {values.std():.4f}"
            controls.append({"type": "info", "label": stats})
        return controls

    def _filter(self, field: str, label: str, tip: str) -> dict[str, Any]:
        return {"id": f"select.{field}", "type": "string", "label": label, "value": getattr(self, field), "tip": tip}
