# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Isaac Sim viewer's Controls tab, laid out like the Newton viewer's panel.

The client's panel (``isaaclab-controls.js``) knows no Isaac Lab settings. It draws whatever
:meth:`ViewerControls.describe` lists, a sequence of sections of typed controls, and posts each edit back.
The host answers those requests on its own thread, so edits are queued and :meth:`ViewerControls.apply` runs them on
Isaac Lab's thread, between steps.

The Controls page follows the sections, names and tooltips of the Newton viewer: Simulation, Camera, Debug Visuals,
Recording, Selection API and Key Bindings. Pausing the simulation, pausing rendering and resetting the episode are
the toolbar's buttons, not the page's. A Newton control that this viewer cannot do yet is
listed disabled, with the reason as its tooltip, so the two panels stay alike.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from isaaclab.utils.images import display_channels, sensor_key_for_gt_type
from isaaclab.visualizers.base_visualizer import _VISUALIZER_MAX_TILES as MAX_TILED_ENVS
from isaaclab.visualizers.camera_follower import CameraFollower

from .isaac_sim_selection import ArticulationSelector

CONTROLS_ROUTE = "/isaaclab/controls"
"""Host route the Controls tab reads its controls from (GET) and posts its edits to (POST)."""

PERSPECTIVE = "Perspective Camera"
"""Name of the viewer's free camera, the first viewport."""

_NOT_YET = "Not available in the Isaac Sim viewer yet"
_NO_ASSET = "None (fixed in environment)"
_ROOT = "Root"
_PHYSICS_NAMES = {"physx": "PhysX", "ovphysx": "OVPhysX", "newton": "Newton MJWarp"}
_CHANNEL_LABELS = {"rgb": "RGB", "depth": "Depth", "normals": "Normals", "segmentation": "Segmentation"}

_BINDINGS = (
    (
        "Camera",
        (
            "Left Click - Look around",
            "WASD - Move while looking around",
            "Middle Click - Orbit",
            "Alt + Left Click - Orbit",
            "Shift + Middle Click - Pan",
            "Ctrl + Middle Click - Dolly",
            "Scroll - Dolly",
        ),
    ),
    (
        "Objects",
        (
            "Left Click - Select",
            "Shift / Ctrl + Left Drag - Select by region",
            "Q / W / E - Select / move / rotate tool",
        ),
    ),
    ("Playback", ("Space - Pause / resume the simulation", "Toolbar screen button - Pause / resume rendering")),
)
"""The Newton viewer's ``Key Bindings`` help, with this viewer's bindings."""


class _Tracking:
    """One tracking camera's follower, with what the task declared for it."""

    def __init__(self, label: str, follower: CameraFollower):
        self.label = label
        self.follower = follower
        self.default = copy.copy(follower.cfg)
        self.default_env = follower.env
        self.error = ""

    def set_path(self, track_path: str | None) -> None:
        """Follow ``track_path``, keeping an unknown asset or an ambiguous body as an error to show."""
        try:
            self.follower.set_track_path(track_path)
            self.error = ""
        except ValueError as exc:
            self.error = str(exc)

    def reset(self) -> None:
        """Restore what the task declared."""
        cfg, default = self.follower.cfg, self.default
        cfg.eye, cfg.lookat = default.eye, default.lookat
        cfg.follow_heading = default.follow_heading
        cfg.heading_smoothing_time_constant = default.heading_smoothing_time_constant
        self.follower.set_env(self.default_env)
        self.set_path(default.track_path)


class ViewerControls:
    """The Controls tab of one Isaac Sim viewer.

    Args:
        viewer: The visualizer. It provides ``show_envs`` (environment ids, or ``None`` for all) and
            ``invalidate_source`` (redraw a sensor source after its view changed).
        num_envs: Number of environments of the scene.
        physics: Name of the physics backend.
        followers: Tracking camera followers by source id and label.
        sensors: Scene sensor image views by source id and label.
        marker_groups: Visualization marker groups, each with ``is_visible``/``set_visibility``; a live view, since
            tasks register their groups after the viewer starts.
        contacts: The contact overlay (``shown``, ``toggle``, ``length_scale``, ``width_scale``), or ``None``.
        articulations: The scene's articulations by name, for the Selection API section.
        recording: The Recording section (:class:`~.isaac_sim_recording.IsaacSimRecording`), or ``None``.
        physics_overlays: Newton's physics overlays (:class:`~.isaac_sim_physics_overlays.PhysicsOverlays`), or
            ``None``.
    """

    def __init__(
        self,
        viewer: Any,
        num_envs: int,
        physics: str | None,
        followers: dict[str, tuple[str, CameraFollower]],
        sensors: dict[str, tuple[str, Any]],
        marker_groups: Iterable[Any],
        contacts: Any,
        articulations: Mapping[str, Any] | None = None,
        recording: Any = None,
        physics_overlays: Any = None,
    ):
        self._viewer = viewer
        self._physics_overlays_source = physics_overlays
        self._num_envs = num_envs
        self._physics = _PHYSICS_NAMES.get(physics or "", physics or "Unknown")
        self._tracking = {source: _Tracking(label, follower) for source, (label, follower) in followers.items()}
        self._sensors = dict(sensors)
        self._marker_groups = marker_groups
        self._contacts = contacts
        self._selector = ArticulationSelector(articulations or {}, num_envs)
        self._recording = recording
        self.fly_speed = 6.0
        """Speed [m/s] at which WASD moves the Perspective Camera; the client reads it from the Controls tab."""
        self.camera_source: str | None = None
        """Source id of the camera whose viewport tab is in front; ``None`` for the Perspective Camera."""
        self._visible_env_count: int | None = None
        self._env_only_source: str | None = None
        """Source id of the tracking camera whose environment alone is drawn, if any."""
        self._pending: list[tuple[str, Any]] = []
        self._lock = threading.Lock()

    # Pages.

    def describe(self) -> dict[str, Any]:
        """Return the Controls tab's sections and their controls' current values.

        A page is ``{"sections": [{"title", "open", "controls": [...]}]}``; a section without a title is drawn without
        a header. Each control has a ``type`` (``text``, ``info``, ``note``, ``warning``, ``error``, ``heading``,
        ``help``, ``separator``, ``button``, ``bool``, ``int``, ``slider``, ``vector``, ``string``, ``select`` or
        ``values``), a ``label`` and, depending on the type, an ``id``, ``value``, ``min``/``max``/``step``/``unit``,
        ``options``, ``rows``, ``disabled`` and ``tip``. A ``values`` control draws its ``rows`` of
        ``{"label", "value"}`` as read-only bars from ``min`` to ``max``.
        """
        return {
            "sections": [
                self._simulation(),
                self._camera(),
                self._debug_visuals(),
                *([self._recording_section()] if self._recording is not None else []),
                {
                    "title": "Selection API",
                    "open": False,
                    "tip": "Select articulations, joints and links by name and inspect their data, as in Newton",
                    "controls": self._selector.controls(),
                },
                {
                    "title": "Key Bindings",
                    "open": False,
                    "tip": "What each camera, keyboard, and mouse control does",
                    "controls": [{"type": "help", "label": title, "value": list(lines)} for title, lines in _BINDINGS],
                },
            ]
        }

    def submit(self, control: str, value: Any) -> None:
        """Queue the client's edit of ``control``; it applies on Isaac Lab's thread with :meth:`apply`."""
        with self._lock:
            self._pending.append((control, value))

    def apply(self) -> None:
        """Apply the queued edits. Isaac Lab calls this between steps."""
        with self._lock:
            pending, self._pending = self._pending, []
        for control, value in pending:
            self._apply(control, value)
        self._selector.sample()

    # Sections, in the Newton viewer's order.

    def _simulation(self) -> dict[str, Any]:
        controls: list[dict[str, Any]] = [{"type": "text", "label": f"Physics: {self._physics}"}]
        if self._num_envs > 1:
            following = self._tracking_env_only
            controls.append({"type": "text", "label": "Visible Envs"})
            controls.append(
                {
                    "id": "render.visible_envs",
                    "type": "slider",
                    "label": "",
                    "value": self.visible_env_count,
                    "min": 1,
                    "max": self._num_envs,
                    "step": 1,
                    "disabled": following,
                    "tip": "Number of environments drawn in the viewer; simulation is unaffected",
                }
            )
            if following:
                controls.append({"type": "info", "label": "Showing only the tracking camera's env"})
            controls.append({"type": "note", "label": "Note: this also changes the scene's sensor cameras."})
        return {
            "title": "Simulation",
            "open": True,
            "tip": "The physics backend and the environments the viewer draws",
            "controls": controls,
        }

    def _recording_section(self) -> dict[str, Any]:
        recording = self._recording.recording
        return {
            "title": "Recording  (REC)" if recording else "Recording",
            "open": False,
            "tip": "Take a screenshot or record a video, with or without the panels",
            "controls": self._recording.controls(),
        }

    def _debug_visuals(self) -> dict[str, Any]:
        controls = [{"type": "heading", "label": "Task Markers"}, *self._task_markers()]
        controls += [{"type": "heading", "label": "Physics Overlays"}, *self._physics_overlays()]
        return {
            "title": "Debug Visuals",
            "open": False,
            "tip": "Task markers, and physics overlays such as joints, contacts and centers of mass",
            "controls": controls,
        }

    def _physics_overlays(self) -> list[dict[str, Any]]:
        def unavailable(label: str) -> dict[str, Any]:
            return {"id": "", "type": "bool", "label": label, "value": False, "disabled": True, "tip": _NOT_YET}

        overlays = self._physics_overlays_source

        def newton_overlay(key: str) -> dict[str, Any]:
            from .isaac_sim_physics_overlays import OVERLAYS

            _, label, tip = OVERLAYS[key]
            if overlays is None or overlays.error is not None:
                return unavailable(label) | ({"tip": overlays.error} if overlays is not None else {})
            return {
                "id": f"overlay.physics.{key}",
                "type": "bool",
                "label": label,
                "value": overlays.shown[key],
                "tip": tip,
            }

        controls = [newton_overlay("joints")]
        contacts = self._contacts
        controls.append(
            {
                "id": "overlay.contacts",
                "type": "bool",
                "label": "Show Contacts",
                "value": bool(contacts and contacts.shown),
                "disabled": contacts is None,
                "tip": "Draw contacts as arrows" if contacts else "No contact sensors in this environment",
            }
        )
        if contacts is not None and contacts.shown:
            controls += [
                {
                    "id": "overlay.contact_length",
                    "type": "slider",
                    "label": "Contact Length",
                    "value": contacts.length_scale,
                    "min": 0.25,
                    "max": 5.0,
                    "step": 0.05,
                    "tip": "Length of the contact arrows",
                },
                {
                    "id": "overlay.contact_width",
                    "type": "slider",
                    "label": "Contact Width",
                    "value": contacts.width_scale,
                    "min": 0.25,
                    "max": 5.0,
                    "step": 0.05,
                    "tip": "Width of the contact arrows",
                },
            ]
        controls.append(unavailable("Show Lidar Hits"))
        controls += [newton_overlay(key) for key in ("springs", "com", "inertia_boxes")]
        return controls

    def _task_markers(self) -> list[dict[str, Any]]:
        markers = list(self._marker_groups)
        controls: list[dict[str, Any]] = [
            {"type": "note", "label": "Note: markers also show in the scene's sensor cameras."}
        ]
        if not markers:
            controls.append(
                {
                    "type": "info",
                    "label": "This task registers no visualization markers",
                    "tip": "Markers such as velocity-command arrows appear when a task enables debug visualization",
                }
            )
        for index, marker in enumerate(markers):
            name = marker.cfg.prim_path.rsplit("/", 1)[-1].replace("_", " ")
            controls.append(
                {
                    "id": f"marker.{index}",
                    "type": "bool",
                    "label": f"Show {name}",
                    "value": bool(marker.is_visible()),
                    "tip": marker.cfg.prim_path,
                }
            )
        if len(markers) > 1:
            controls.append(
                {
                    "id": "marker.all",
                    "type": "button",
                    "label": "Show All",
                    "value": True,
                    "tip": "Show every marker group",
                }
            )
            controls.append(
                {
                    "id": "marker.all",
                    "type": "button",
                    "label": "Hide All",
                    "value": False,
                    "tip": "Hide every marker group",
                    "inline": True,
                }
            )
        return controls

    def _camera(self) -> dict[str, Any]:
        # The settings follow the camera whose viewport tab is in front, as the Newton viewer's follow its view.
        source = self.camera_source
        if source in self._tracking:
            controls = self._tracking_controls(source, self._tracking[source])
        elif source in self._sensors:
            label, view = self._sensors[source]
            controls = self._sensor_controls(source, label, view)
        else:
            controls = [
                {"type": "heading", "label": PERSPECTIVE},
                self._focal_length(None),
                {
                    "id": "camera.fly_speed",
                    "type": "slider",
                    "label": "Camera Speed",
                    "value": self.fly_speed,
                    "min": 0.5,
                    "max": 50.0,
                    "step": 0.5,
                    "unit": "m/s",
                    "publish": "isaaclabFlySpeed",
                    "tip": "How fast WASD moves the camera while you look around; Shift doubles it",
                },
            ]
        return {
            "title": "Camera",
            "open": True,
            "tip": "Settings of the camera whose viewport tab is in front",
            "controls": controls,
        }

    def _focal_length(self, source: str | None) -> dict[str, Any]:
        return {
            "id": f"camera.focal_length.{source or ''}",
            "type": "slider",
            "label": "Focal Length",
            "value": round(self._viewer.focal_length(source), 1),
            "min": 5.0,
            "max": 64.0,
            "step": 0.5,
            "unit": "mm",
            "tip": "Lens focal length of the camera; smaller values see a wider area",
        }

    def _tracking_controls(self, source: str, tracking: _Tracking) -> list[dict[str, Any]]:
        cfg = tracking.follower.cfg
        asset, _, body = (cfg.track_path or "").partition("/")
        key = f"tracking.{source}"
        controls = [
            {"type": "heading", "label": tracking.label},
            self._focal_length(source),
            {
                "id": f"{key}.env",
                "type": "int",
                "label": "Environment",
                "value": tracking.follower.env,
                "min": 0,
                "max": self._num_envs - 1,
                "tip": "Environment the camera follows",
            },
            {
                "id": f"{key}.asset",
                "type": "select",
                "label": "Asset",
                "value": asset or _NO_ASSET,
                "options": [_NO_ASSET, *tracking.follower.asset_names()],
                "tip": "Scene asset the camera follows. None keeps it fixed relative to the environment",
            },
        ]
        if asset:
            controls.append(
                {
                    "id": f"{key}.body",
                    "type": "select",
                    "label": "Body",
                    "value": body or _ROOT,
                    "options": [_ROOT, *tracking.follower.body_names(asset)],
                    "tip": "Body of the asset the camera follows. Root follows the asset itself",
                }
            )
        controls += [
            {
                "id": f"{key}.env_only",
                "type": "bool",
                "label": "Show Only This Env",
                "value": self._env_only_source == source,
                "tip": "Draw only the camera's environment, following it when the environment changes",
            },
            {
                "id": f"{key}.eye",
                "type": "vector",
                "label": "Eye (m)",
                "value": list(cfg.eye),
                "tip": "Camera position, as an offset from the followed asset or the environment origin",
            },
            {
                "id": f"{key}.lookat",
                "type": "vector",
                "label": "Look At (m)",
                "value": list(cfg.lookat),
                "tip": "Point the camera looks at, as an offset from the followed asset or the environment origin",
            },
        ]
        if asset:
            controls.append(
                {
                    "id": f"{key}.follow_heading",
                    "type": "bool",
                    "label": "Follow Heading",
                    "value": cfg.follow_heading,
                    "tip": "Turn with the asset's heading, so the camera stays behind it and level",
                }
            )
            if cfg.follow_heading:
                controls.append(
                    {
                        "id": f"{key}.smoothing",
                        "type": "slider",
                        "label": "Smoothing",
                        "value": cfg.heading_smoothing_time_constant,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "unit": "s",
                        "tip": "Heading filter time constant; larger values damp turns more but lag",
                    }
                )
        controls.append(
            {
                "id": f"{key}.reset",
                "type": "button",
                "label": "Reset to Task Default",
                "tip": "Restore what the task declared for this camera",
            }
        )
        if tracking.error:
            controls.append({"type": "error", "label": tracking.error})
        return controls

    def _sensor_controls(self, source: str, label: str, view: Any) -> list[dict[str, Any]]:
        key = f"sensor.{source}"
        camera = view.camera
        controls: list[dict[str, Any]] = [{"type": "heading", "label": label}]
        options = self._channel_options(view)
        if options:
            current = tuple(view.cfg.channels)
            labels = [label for label, channels in options]
            value = next((label for label, channels in options if channels == current), None)
            if value is None:
                labels.append(value := "Custom")
            controls.append(
                {
                    "id": f"{key}.channel",
                    "type": "select",
                    "label": "Channel",
                    "value": value,
                    "options": labels,
                    "tip": "Which output of the sensor is shown: its color image, depth, normals, or segmentation",
                }
            )
            if "depth" in view.cfg.channels:
                controls.append(
                    {
                        "id": f"{key}.depth_range",
                        "type": "vector",
                        "label": "Depth Range (m)",
                        "value": list(view.cfg.depth_range),
                        "tip": "Distances mapped to the ends of the depth color scale",
                    }
                )
        count = getattr(camera, "num_instances", 1)
        if count > 1:
            limit = min(count, MAX_TILED_ENVS)
            shown = len(view.cfg.envs)
            controls.append(
                {
                    "id": f"{key}.tiles",
                    "type": "int",
                    "label": "Tiled Envs",
                    "value": shown,
                    "min": 1,
                    "max": limit,
                    "tip": "How many environments are shown side by side, from"
                    f" environment 0 (up to {limit}). 1 shows one.",
                }
            )
            controls.append(
                {
                    "id": f"{key}.env",
                    "type": "int",
                    "label": "Environment",
                    "value": view.cfg.envs[0] if view.cfg.envs else 0,
                    "min": 0,
                    "max": count - 1,
                    "disabled": shown > 1,
                    "tip": "Environment whose camera is shown when Tiled Envs is 1",
                }
            )
        return controls

    @staticmethod
    def _channel_options(view: Any) -> list[tuple[str, tuple[str, ...]]]:
        """The sensor's display channels by label, as the Newton viewer offers them."""
        data_types = view.camera.cfg.data_types
        available = display_channels(data_types)
        options = []
        for channel in available:
            key = sensor_key_for_gt_type(channel, frozenset(data_types))
            label = key if channel == "rgb" and key not in ("rgb", "rgba") else _CHANNEL_LABELS[channel]
            options.append((label, (channel,)))
        if len(available) > 1:
            options.append(("All", tuple(available)))
        return options

    # Visible environments.

    @property
    def _tracking_env_only(self) -> bool:
        return self._env_only_source in self._tracking

    @property
    def visible_env_count(self) -> int:
        """Number of environments shown."""
        if self._tracking_env_only:
            return 1
        return self._visible_env_count if self._visible_env_count is not None else self._num_envs

    def _apply_visible_envs(self) -> None:
        if self._tracking_env_only:
            ids = [self._tracking[self._env_only_source].follower.env]
        elif self._visible_env_count is not None and self._visible_env_count < self._num_envs:
            ids = list(range(self._visible_env_count))
            tracking = next(iter(self._tracking.values()), None)
            if tracking is not None and tracking.follower.env not in ids:
                # the Tracking Camera's own environment is always drawn: it takes the place of the last one counted
                ids = sorted([*ids[:-1], tracking.follower.env])
        else:
            ids = None
        self._viewer.show_envs(ids)

    # Edits.

    def _apply(self, control: str, value: Any) -> None:
        """Apply one edit; an edit of a control that no longer exists is dropped."""
        kind, _, rest = control.partition(".")
        viewer, contacts = self._viewer, self._contacts
        if control == "render.visible_envs":
            self._visible_env_count = max(1, min(int(value), self._num_envs))
            self._apply_visible_envs()
        elif control == "overlay.contacts" and contacts is not None:
            if bool(value) != contacts.shown:
                contacts.toggle()
        elif control.startswith("overlay.physics.") and self._physics_overlays_source is not None:
            self._physics_overlays_source.set(control.removeprefix("overlay.physics."), bool(value))
        elif control == "overlay.contact_length" and contacts is not None:
            contacts.length_scale = min(max(float(value), 0.25), 5.0)
        elif control == "overlay.contact_width" and contacts is not None:
            contacts.width_scale = min(max(float(value), 0.25), 5.0)
        elif kind == "marker":
            markers = list(self._marker_groups)
            for marker in markers if rest == "all" else markers[int(rest) : int(rest) + 1]:
                marker.set_visibility(bool(value))
        elif control.startswith("camera.focal_length."):
            source = control.removeprefix("camera.focal_length.") or None
            if source is None or source in self._tracking:
                viewer.set_focal_length(source, min(max(float(value), 5.0), 64.0))
        elif control == "camera.fly_speed":
            self.fly_speed = min(max(float(value), 0.5), 50.0)
        elif control == "camera.active":
            self.camera_source = value if value in self._tracking or value in self._sensors else None
            if self._recording is not None:
                self._recording.follow(self.camera_source)
        elif kind == "tracking":
            source, _, field = rest.rpartition(".")
            if source in self._tracking:
                self._apply_tracking(self._tracking[source], field, value)
                viewer.invalidate_source(source)
        elif kind == "select":
            self._selector.apply(rest, value)
        elif kind == "recording" and self._recording is not None:
            self._recording.apply(rest, value)
        elif kind == "sensor":
            source, _, field = rest.rpartition(".")
            if source in self._sensors:
                self._apply_sensor(self._sensors[source][1], field, value)
                viewer.invalidate_source(source)

    def _apply_tracking(self, tracking: _Tracking, field: str, value: Any) -> None:
        follower, cfg = tracking.follower, tracking.follower.cfg
        asset = (cfg.track_path or "").partition("/")[0]
        if field == "env_only":
            source = next(source for source, other in self._tracking.items() if other is tracking)
            self._env_only_source = source if value else None
            self._apply_visible_envs()
        elif field == "env" and 0 <= int(value) < self._num_envs:
            follower.set_env(int(value))
            self._apply_visible_envs()  # a camera that shows only its environment follows it
        elif field == "asset":
            tracking.set_path(None if value == _NO_ASSET else str(value))
        elif field == "body" and asset:
            tracking.set_path(asset if value == _ROOT else f"{asset}/{value}")
        elif field in ("eye", "lookat") and len(value) == 3:
            setattr(cfg, field, tuple(float(v) for v in value))
        elif field == "follow_heading":
            cfg.follow_heading = bool(value)
        elif field == "smoothing":
            cfg.heading_smoothing_time_constant = min(max(float(value), 0.0), 2.0)
        elif field == "reset":
            tracking.reset()
            self._apply_visible_envs()

    def _apply_sensor(self, view: Any, field: str, value: Any) -> None:
        cfg = view.cfg
        count = getattr(view.camera, "num_instances", 1)
        if field == "channel":
            channels = dict(self._channel_options(view)).get(str(value))
            if channels is not None:
                cfg.channels = channels
        elif field == "depth_range" and len(value) == 2 and 0.0 <= float(value[0]) < float(value[1]):
            cfg.depth_range = (float(value[0]), float(value[1]))
        elif field == "tiles":
            tiles = max(1, min(int(value), count, MAX_TILED_ENVS))
            cfg.envs = tuple(range(tiles)) if tiles > 1 else (cfg.envs[0] if len(cfg.envs) == 1 else 0,)
        elif field == "env" and len(cfg.envs) == 1 and 0 <= int(value) < count:
            cfg.envs = (int(value),)
