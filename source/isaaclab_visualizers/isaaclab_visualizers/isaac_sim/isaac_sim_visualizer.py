# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visualizer that displays an Isaac Lab simulation in the Isaac Sim 7 viewer application."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import logging
import os
import re
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from pxr import UsdGeom

from isaaclab.app.sim_launcher import VIEWER_CAMERA_PREFIX
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import create_rotation_matrix_from_view, matrix_from_quat, quat_from_matrix
from isaaclab.visualizers.base_visualizer import BaseVisualizer
from isaaclab.visualizers.camera_follower import CameraFollower
from isaaclab.visualizers.visualizer_cfg import PerspectiveCameraCfg, VisualizerCfg

from .isaac_sim_camera_controls import CAMERA_SOURCE_PREFIX
from .isaac_sim_contacts import ContactOverlay
from .isaac_sim_controls import CONTROLS_ROUTE, ViewerControls
from .isaac_sim_physics_overlays import PhysicsOverlays
from .isaac_sim_recording import IsaacSimRecording
from .isaac_sim_visualizer_cfg import IsaacSimBackendCfg

if TYPE_CHECKING:
    from isaaclab.sensors.camera import Camera
    from isaaclab.visualizers.image_view import ImageView

logger = logging.getLogger(__name__)


def _camera_path(view: ImageView) -> str:
    """Return the prim path of a view's camera, resolved to the first displayed environment."""
    env = view.cfg.envs[0] if view.cfg.envs else 0
    return re.sub(r"env_(?:\[\^/\]\+|\.\*)", f"env_{env}", view.camera.cfg.prim_path)


class IsaacSimVisualizer(BaseVisualizer):
    """Isaac Sim 7 viewer application on Isaac Lab's own OVRTX scene.

    Launch preparation declares the viewer's perspective cameras as ordinary scene cameras on
    :attr:`IsaacSimBackendCfg.renderer_cfg`. Isaac Lab creates that renderer's scene stage through a USD context it
    owns, and the host attaches its own context to it, so the host's stage tree and property panes read the stage
    Isaac Lab renders. Each frame, Isaac Lab applies the host's queued commands at its open ordinal, renders the viewer
    cameras, and hands their images to the host through a callback source, which streams them to its client. Isaac Lab
    keeps its own loop and physics; the host runs no scheduler.

    The perspective view is the host's own free camera: its navigation moves the declared viewer camera sensor. Any
    other view (a tracking camera or a scene sensor) is streamed as the sensor renders it, in a viewport of its own
    (``Viewport > New Viewport``), and the host never moves it.
    """

    def __init__(self, cfg: VisualizerCfg):
        """Initialize visualizer state.

        Args:
            cfg: Shared visualizer settings whose ``backend`` is an :class:`IsaacSimBackendCfg`.
        """
        super().__init__(cfg)
        self.backend_cfg: IsaacSimBackendCfg = cfg.backend
        self._app_client_root = self.backend_cfg.app_client_root or os.environ.get("ISAACLAB_ISAAC_SIM_APP_CLIENT_ROOT")
        self._resources = contextlib.ExitStack()
        self._host = None
        self._desktop = None
        self._opener = None
        self._scene = None
        """Isaac Lab's scene stage, which the host reads sealed."""
        self._app_client: Path | None = None
        """Copy of the viewer app's client with Isaac Lab's Controls tab, which the host serves and the window runs."""
        self._controls: ViewerControls | None = None
        """The Controls tab's settings."""
        self._client: Path | None = None
        """Patched copy of the Isaac Sim client the viewer starts, or ``None`` for the installed one."""
        self._viewports: dict[str, ImageView] = {}
        """Viewer camera image view per host render product."""
        self._sources: dict[str, ImageView] = {}
        """Tracking-camera and scene-sensor image views, each a viewport source the client can open."""
        self._visible: dict[str, bool] = {}
        """Whether a client pane currently shows each source."""
        self._followers: dict[str, CameraFollower] = {}
        """Pose source of each tracking-camera viewport source."""
        self._source_shown: set[str] = set()
        self._managed_frames = None
        self._shown: set[str] = set()
        """Products whose current frame the host has; a viewport that becomes visible gets one first."""
        self._marker_revision = -1
        self._next_render = 0.0
        self._drained_changes = False
        """Whether the commands drained after the last render changed the stage, so the next render is due."""
        self._idle_sources: set[str] = set()
        """Tracking-camera sources whose camera the renderer leaves out of its steps while their pane is hidden."""
        self._running = False
        self._rendering_paused = False
        self._resume_rendering = False
        self._projections: dict[int, np.ndarray] = {}
        """Projection matrix of each viewer camera, which does not change after the first frame."""
        self._focal_lengths: dict[str | None, float] = {}
        """Focal length [mm] set from the Controls tab per camera source, ``None`` for the Perspective Camera."""
        self._contacts: ContactOverlay | None = None
        self._physics_overlays: PhysicsOverlays | None = None
        self._overlay_envs: list[int] | None = None
        """Environments the overlays are drawn for: the visualizer's, narrowed by the Controls tab's visible envs."""
        self._renderer = None

    @property
    def client_url(self) -> str:
        """Address that opens the viewer in a browser, including the launch token."""
        return f"{self._host.url}/index.html?entry=index.js&token={self._host.token}"

    def initialize(self, sim: SimulationContext, *, cameras: list[PerspectiveCameraCfg | Camera]) -> None:
        """Start the Isaac Sim 7 host on Isaac Lab's scene stage and open its client.

        Args:
            sim: Simulation owner that provides the authored stage and scene data.
            cameras: Resolved perspective settings and borrowed scene sensors, in display order.
        """
        if self._is_initialized:
            logger.debug("[IsaacSimVisualizer] initialize() called while already initialized.")
            return
        if not self.cfg.headless and self.backend_cfg.ui == "desktop" and self._app_client_root is None:
            raise ValueError(
                "IsaacSimBackendCfg.app_client_root (or ISAACLAB_ISAAC_SIM_APP_CLIENT_ROOT) is required for"
                " ui='desktop'."
            )
        super().initialize(sim, cameras=cameras)
        views = [view for view in self._image_views if view.camera is not None]
        tracking_cfgs = self.backend_cfg.tracking_cameras
        tracking = [view for view in views if view.camera.cfg.prim_path in tracking_cfgs]
        sensors = [view for view in views if not view.camera.cfg.prim_path.startswith(VIEWER_CAMERA_PREFIX)]
        views = [view for view in views if view not in sensors and view not in tracking]
        sensors = tracking + sensors
        if not views:
            raise ValueError(
                "The Isaac Sim viewer shows the perspective cameras that launch preparation declares; pass the"
                " environment config to launch_simulation so they are declared before scene construction."
            )
        self._viewports = {f"/IsaacLabViewer/Viewport_{index}": view for index, view in enumerate(views)}
        self._sources = {f"{CAMERA_SOURCE_PREFIX}{index}": view for index, view in enumerate(sensors)}
        if tracking:
            scene = sim.get_scene_data_provider().get_interactive_scene()
            if scene is None:
                raise ValueError("A tracking camera needs an interactive scene to follow.")
            for source_id, view in self._sources.items():
                if view in tracking:
                    # a bad env_index or track_path raises here, not on a frame
                    self._followers[source_id] = CameraFollower(
                        tracking_cfgs[view.camera.cfg.prim_path], scene, self._env_ids
                    )
        renderer = sim.get_or_create_backend(self.backend_cfg.renderer_cfg)
        self._renderer = renderer
        self._contacts = ContactOverlay(renderer, f"IsaacLabViewer_{id(self)}")
        if self.cfg.enable_markers:
            # the renderer is shared with the scene's cameras, so the viewer gives its marker groups back on close
            self._resources.callback(setattr, renderer, "marker_groups", renderer.marker_groups)
            renderer.marker_groups = sim.vis_marker_registry.get_groups().values()
        self._resources.callback(self._contacts.close)
        self._physics_overlays = PhysicsOverlays(sim, renderer, f"IsaacLabViewer_{id(self)}_physics")
        self._resources.callback(self._physics_overlays.close)
        self._overlay_envs = self._env_ids
        labels = self._source_labels()
        # the Perspective Camera first, then the tracking cameras and sensors, as in each viewport's camera dropdown
        recorded = {"Perspective Camera": next(iter(self._viewports))} | {labels[s]: s for s in self._sources}
        self._recording = IsaacSimRecording(self.backend_cfg.recording, recorded, self.cfg.window.fps)
        self._resources.callback(self._recording.close)
        self._controls = ViewerControls(
            self,
            num_envs=sim.get_scene_data_provider().num_envs,
            physics=self.physics_backend,
            followers={source: (labels[source], follower) for source, follower in self._followers.items()},
            sensors={
                source: (labels[source], view)
                for source, view in self._sources.items()
                if source not in self._followers
            },
            marker_groups=renderer.marker_groups if self.cfg.enable_markers else (),
            contacts=self._contacts,
            articulations=getattr(sim.get_scene_data_provider().get_interactive_scene(), "articulations", None),
            recording=self._recording,
            physics_overlays=self._physics_overlays,
        )
        try:
            self._start_host(sim, renderer)
        except BaseException:
            self._resources.close()  # a half-started host would keep its port, stage context and window
            raise
        self._log_initialization_table(
            logger=logger,
            title="IsaacSimVisualizer Configuration",
            rows=[
                ("ui", "headless" if self.cfg.headless else self.backend_cfg.ui),
                ("viewports", len(self._viewports)),
                ("fps", self.cfg.window.fps),
            ],
        )
        self._running = True
        self._is_initialized = True

    def _start_host(self, sim: SimulationContext, renderer) -> None:
        """Run the Isaac Sim 7 application host, with its panes and transport controls, on Isaac Lab's scene stage."""
        from sim_viewer.cli import client_roots_for_backend

        from isaacsim.application.host import AppHost, ViewportSpec
        from isaacsim.application.host.impl.transport import Access
        from isaacsim.common.interfaces import RationalRate
        from isaacsim.context.usd import Backend, make_usd_context
        from isaacsim.viewports.presentation import FrameEncoder

        from .isaac_sim_camera_controls import CONTACTS_ROUTE, CONTACTS_VERB, RENDER_PAUSE_ROUTE, RENDER_PAUSE_VERB
        from .isaac_sim_host_adapter import attach_managed_frames
        from .isaac_sim_host_stage import FrameStore, SceneWriter
        from .isaac_sim_host_world import HostWorldOpener
        from .isaac_sim_manipulation import AssetOwners, asset_manipulation, use_stage_world_matrices

        scene = self._scene = renderer.scene
        if scene.usd_context is None:
            raise RuntimeError("The viewer's renderer has no USD context for its scene stage; check its usd_context.")
        context = make_usd_context(Backend.OVSTAGE)
        context.attach(scene.usd_context.stage_id)
        self._resources.callback(context.close)
        directory = Path(self._resources.enter_context(tempfile.TemporaryDirectory(prefix="isaaclab_isaac_sim_")))
        scene_file = directory / "scene.usda"
        # The host's authoring session reads attribute types and authors edits from Isaac Lab's authored layer.
        sim.stage.GetRootLayer().Export(str(scene_file))
        up = (0.0, 1.0, 0.0) if UsdGeom.GetStageUpAxis(sim.stage) == UsdGeom.Tokens.y else (0.0, 0.0, 1.0)
        # The perspective views are the host's free cameras: its navigation moves their sensors. Each is declared at
        # the shape of the layout's viewport, not of the whole window.
        specs = [
            ViewportSpec(
                index=index,
                product=product,
                camera=view.camera.cfg.prim_path,
                resolution=(view.camera.cfg.width, view.camera.cfg.height),
            )
            for index, (product, view) in enumerate(self._viewports.items())
        ]
        cameras = {
            view.camera.cfg.prim_path: (lambda matrix, view=view: self._move_camera(view, matrix))
            for view in self._viewports.values()
        }
        provider = sim.get_scene_data_provider()
        owners = AssetOwners(provider.get_interactive_scene())
        self._resources.callback(use_stage_world_matrices())
        self._opener = HostWorldOpener(
            scene_file,
            context,
            SceneWriter(scene, cameras),
            specs,
            FrameStore(),
            RationalRate(int(self.cfg.window.fps)),
            up,
            UsdGeom.GetStageMetersPerUnit(sim.stage),
            scene.clone_copies,
            renderer,
            lambda world, authoring: asset_manipulation(
                world, authoring, owners, provider.backend.transform_paths, sim.forward
            ),
            owners,
        )
        from isaacsim.application.client.impl.launch import client_directory

        from .isaac_sim_camera_controls import app_client_with_controls, patched_client

        copy = Path(self._resources.enter_context(tempfile.TemporaryDirectory(prefix="isaaclab_client_")))
        client_roots = client_roots_for_backend("web")
        if self._app_client_root is not None:
            self._app_client = app_client_with_controls(Path(self._app_client_root), copy)
            client_roots = [("/app/", self._app_client / "renderer"), *client_roots[1:]]
        self._client = patched_client(client_directory(), copy)
        if self._client is not None:
            client_roots = [
                (prefix, self._client / "renderer") if prefix == "/" else (prefix, root)
                for prefix, root in client_roots
            ]

        def viewport(index: int) -> ViewportSpec:
            # The host counts every viewport it ever opened, so a client that reconnects or remounts its viewport asks
            # for a new index. Reuse the declared cameras under that index, which the host keys the viewport's demand
            # and state by; it refuses a camera that another open viewport still uses.
            return dataclasses.replace(specs[index % len(specs)], index=index)

        from isaacsim.common.interfaces import Query

        # Hide the stage's bookkeeping and the renderer's products from the stage tree; the scene is under /World.
        roots = context.read(Query("/"), "usd-children")[0]
        hidden = tuple(root for root in roots if root not in ("/World", "/physicsScene"))
        self._host = AppHost(
            open_world=self._opener,
            hidden_roots=hidden,
            scene=str(scene_file),
            viewports=[],
            viewport_factory=viewport,
            encoder=FrameEncoder("auto"),
            renderer_name="ovrtx",
            world_up=up,
            host="127.0.0.1",
            port=self.backend_cfg.port,
            client_roots=client_roots,
            content_writes=True,
            stage_writes=True,
        )
        # Cleanup runs in reverse: the host stops, which closes the clients' panes, before the sources are removed.
        self._register_sources()
        self._resources.callback(self._host.stop)
        if self._sources:
            self._managed_frames = attach_managed_frames(self._host, list(self._sources))
            self._resources.callback(self._managed_frames.close)
        # The client enables a button only for a verb the host lists; its click posts to the route.
        self._host.inbox.register(RENDER_PAUSE_VERB, lambda command: self.is_rendering_paused())
        self._host.router.add("POST", RENDER_PAUSE_ROUTE, self._toggle_rendering, access=Access.SESSION)
        self._host.inbox.register(CONTACTS_VERB, lambda command: self._contacts.shown)
        self._host.router.add("POST", CONTACTS_ROUTE, self._toggle_contacts, access=Access.SESSION)
        # The Controls tab reads its controls and posts its edits; the edits apply between Isaac Lab's steps.
        self._host.router.add("GET", CONTROLS_ROUTE, lambda request: self._controls.describe(), access=Access.SESSION)
        self._host.router.add("POST", CONTROLS_ROUTE, self._edit_control, access=Access.SESSION)
        # A client that connects reads its camera before the first drain, and the sensors' initial poses are pending.
        scene.commit()
        self._host.start()
        # Isaac Lab is already running, so the viewer's transport controls start in Playing.
        self._play()
        if not self.cfg.headless and self.backend_cfg.ui == "browser":
            self._log_viewer_url("IsaacSimVisualizer", self.client_url)
        elif not self.cfg.headless:
            self._open_desktop()

    def _open_desktop(self) -> None:
        """Open the Electron window attached to the host that this process runs."""
        from unittest import mock

        from isaacsim.application.client import start_desktop
        from isaacsim.application.client.impl import launch

        # Electron loads the renderer from the client it starts from, not from the host, so a patched client (camera
        # controls) has to be the one it starts. The launcher always starts the installed client otherwise.
        client = self._client
        with mock.patch.object(launch, "client_directory", lambda: client) if client is not None else nullcontext():
            self._desktop = start_desktop(
                self._app_client / "main.cjs",
                environment={
                    "SIM_VIEWER_ATTACH_URL": self._host.url,
                    "SIM_VIEWER_ATTACH_TOKEN": self._host.token,
                    **({"ISAACLAB_WINDOW_ICON": icon} if (icon := self._window_icon()) else {}),
                },
            )
        self._resources.callback(self._desktop.close)

    def _window_icon(self) -> str | None:
        """The desktop window's icon: the configured one, else the Isaac Sim icon of an installed Isaac Sim app."""
        if self.backend_cfg.window_icon:
            return self.backend_cfg.window_icon
        spec = importlib.util.find_spec("isaacsim")
        patterns = ("exts/isaacsim.app.setup/data/omni.isaac.sim.png", "exts/isaacsim.app.*/data/app/isaacsim.png")
        for root in spec.submodule_search_locations if spec and spec.submodule_search_locations else ():
            for pattern in patterns:
                if found := sorted(Path(root).glob(pattern)):
                    return str(found[0])
        return None

    def _move_camera(self, view: ImageView, local: np.ndarray) -> None:
        """Move a viewer camera sensor to the local transform the host's navigation wrote.

        Args:
            view: The camera's image view.
            local: Row-major camera transform relative to the camera's parent, which is the identity-posed ``/World``.
        """
        camera = view.camera
        position = torch.as_tensor(local[3, :3], dtype=torch.float32, device=camera.device).unsqueeze(0)
        # USD matrices multiply row vectors, so the rotation's columns are the rows of the upper 3x3 block.
        rotation = torch.as_tensor(local[:3, :3].T, dtype=torch.float32, device=camera.device)
        camera.set_world_poses(position, quat_from_matrix(rotation).unsqueeze(0), convention="opengl")
        view.redraw()

    def _follow(self, source_id: str, view: ImageView) -> None:
        """Move a tracking camera to where its follower says it should be."""
        pose = self._followers[source_id].pose(self._sim_time)
        if pose is None:
            return
        camera = view.camera
        eye, target = (torch.tensor([point], dtype=torch.float32) for point in pose)
        rotation = quat_from_matrix(create_rotation_matrix_from_view(eye, target, "Z", device="cpu"))
        camera.set_world_poses(eye.to(camera.device), rotation.to(camera.device), convention="opengl")
        view.redraw()

    # Hooks of the Controls tab (isaac_sim_controls.py), called on Isaac Lab's thread.

    def show_envs(self, env_ids: list[int] | None) -> None:
        """Draw only ``env_ids`` (``None`` for all) in every camera of the shared renderer, like the Newton viewer."""
        num_envs = len(self._renderer._env_paths)
        if not num_envs:
            return
        visible = np.ones(num_envs, dtype=bool)
        if env_ids is not None:
            visible[:] = False
            visible[np.asarray(env_ids, dtype=int)] = True
        self._renderer.set_environment_visibility(visible)
        self._overlay_envs = self._env_ids if env_ids is None else list(env_ids)
        for view in (*self._viewports.values(), *self._sources.values()):
            view.redraw()

    def focal_length(self, source_id: str | None) -> float:
        """Focal length [mm] of a tracking camera, or of the Perspective Camera for ``None``."""
        if source_id in self._focal_lengths:
            return self._focal_lengths[source_id]
        return float(self._camera_view(source_id).camera.cfg.spawn.focal_length)

    def set_focal_length(self, source_id: str | None, focal_length: float) -> None:
        """Change the lens of a tracking camera, or of the Perspective Camera for ``None``, keeping its aperture.

        Isaac Lab's thread only: the new calibration goes to the renderer through the camera sensor.
        """
        view = self._camera_view(source_id)
        camera = view.camera
        width, height = camera.cfg.width, camera.cfg.height
        focal = focal_length / camera.cfg.spawn.horizontal_aperture * width  # [pixel], square pixels
        matrix = torch.tensor(
            [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=camera.device,
        )
        camera.set_intrinsic_matrices(matrix.expand(camera.num_instances, 3, 3).contiguous(), focal_length=focal_length)
        self._focal_lengths[source_id] = float(focal_length)
        self._projections.pop(id(view), None)  # the gizmo's cached lens
        if source_id is None:
            view.redraw()
            self._shown.clear()
        else:
            self.invalidate_source(source_id)

    def _camera_view(self, source_id: str | None) -> ImageView:
        return next(iter(self._viewports.values())) if source_id is None else self._sources[source_id]

    def invalidate_source(self, source_id: str) -> None:
        """Show a camera source's changed settings now, also while the simulation is paused."""
        view = self._sources[source_id]
        if source_id in self._followers:
            self._follow(source_id, view)
        view.invalidate()
        self._source_shown.discard(source_id)

    def _edit_control(self, request: Any) -> dict[str, bool]:
        """Queue an edit from the Controls tab, on the host's thread."""
        edit = request.json()
        self._controls.submit(str(edit.get("id", "")), edit.get("value"))
        return {"queued": True}

    def _render_frame(self) -> None:
        """Apply the host's commands and render the shown viewports, at most ``window.fps`` times a second."""
        now = time.monotonic()
        if now < self._next_render:
            return
        self._next_render = now + 1.0 / self.cfg.window.fps
        time_ns = int(self._sim_time * 1e9)
        # The commands drained after the previous render are sealed by this frame's render.
        changed, self._drained_changes = self._drained_changes, False
        if self._opener.redraw:
            # A pick or a new selection outline needs a render even when the scene is unchanged.
            self._opener.redraw = False
            changed = True
        changed |= self._contacts.update(self._sim, self._env_ids, self.physics_backend)
        changed |= self._physics_overlays.update(self._overlay_envs)
        if changed:
            for view in self._viewports.values():
                view.redraw()
        if self.cfg.enable_markers and self._marker_revision != self._sim.vis_marker_registry.revision:
            self._marker_revision = self._sim.vis_marker_registry.revision
            for view in self._viewports.values():
                view.redraw()
        if self._managed_frames is not None:
            self._managed_frames.update()  # applies the clients' pane changes, also while rendering is paused
        if self._rendering_paused:
            # No render seals the commands' writes, so the host's readers get a seal of their own.
            self._scene.commit()
            self._drained_changes |= self._opener.drain(time_ns)
            return
        if self._resume_rendering:  # every viewport gets a current frame first
            self._resume_rendering = False
            self._shown.clear()
            self._source_shown.clear()
            for view in self._viewports.values():
                view.redraw()
        self._idle_hidden_trackers()
        frame_id = self._sim.get_physics_step_count()
        published = False
        self._shown &= self._opener.enabled
        for product, view in self._viewports.items():
            if product not in self._opener.enabled:
                continue
            fresh = view.frame.timestamp != frame_id or product not in self._shown
            image = view.read(frame_id)
            if image is not None:
                self._recording.capture(product, image, fresh)
            if image is None or not fresh:
                continue
            self._shown.add(product)
            camera, transforms = self._calibration(view)
            self._opener.frames.publish(
                product,
                self._to_frame(image),
                time_ns,
                generation=self._host.simulation.progress.generation,
                camera=camera,
                transforms=transforms,
            )
            published = True
        generation = self._host.simulation.progress.generation
        for source_id, view in self._sources.items():
            if not self._visible.get(source_id):
                self._source_shown.discard(source_id)
                continue
            if source_id in self._followers:
                self._follow(source_id, view)
            fresh = view.frame.timestamp != frame_id or source_id not in self._source_shown
            image = view.read(frame_id)
            if image is not None:
                self._recording.capture(source_id, image, fresh)
            if image is None or not fresh:
                continue
            self._source_shown.add(source_id)
            self._opener.frames.publish(
                source_id,
                self._to_frame(image),
                time_ns,
                generation=generation,
            )
        # A render seals the commands' writes; without one they stay at the open ordinal until the next.
        if published:
            self._opener.published()
            self._host.simulation.request_redraw()
        # Draining after the render saves a seal: the host's readers read the stage the render just sealed, and the
        # commands' writes wait at the open ordinal for the next render to seal them. A frame that rendered no
        # viewport (no pane shown, or nothing changed while paused) seals here instead, so the host never reads a
        # stage older than this frame.
        if not published:
            self._scene.commit()
        self._drained_changes |= self._opener.drain(time_ns)

    def _idle_hidden_trackers(self) -> None:
        """Leave the tracking cameras of hidden panes out of the renderer's steps; they render again when shown.

        The renderer renders every camera in each step, so a hidden tracking camera would cost a full render per
        frame. Only the viewer's own tracking cameras idle: a scene sensor stays in every step for the task.
        """
        for source_id in self._followers:
            idle = not self._visible.get(source_id)
            if idle != (source_id in self._idle_sources):
                self._renderer.set_idle(self._sources[source_id].camera._render_data, idle)
                if idle:
                    self._idle_sources.add(source_id)
                else:
                    self._idle_sources.discard(source_id)

    def _to_frame(self, image):
        """Return a sensor image as the contiguous numpy array the host's frames take."""
        return np.ascontiguousarray(image.numpy())

    def _calibration(self, view: ImageView) -> tuple:
        """Describe a just-rendered viewport image for the client's transform gizmo.

        The client draws the gizmo only over an image whose camera and selected transforms it knows. Isaac Lab renders
        the image synchronously from the stage it just sealed, so the stage's current matrices match it.

        Returns:
            The camera calibration (an ``isaacsim.viewports.manager.CameraSnapshot``, or ``None`` if unavailable) and
            the world matrices of the selected prims and selection pivots, keyed by path or pivot key.
        """
        from isaacsim.common.interfaces import Query
        from isaacsim.viewports.manager import CameraSnapshot

        selections = self._opener.gizmo.selections()
        if not selections:  # nothing to draw a gizmo for, so skip reading the camera back from the device
            return None, ()
        context, camera = self._opener._context, view.camera

        def world(path: str) -> np.ndarray:
            return np.asarray(context.read(Query(path), "omni:fabric:worldMatrix"), dtype=float).reshape(4, 4)

        try:
            height, width = camera.image_shape
            projection = self._projections.get(id(view))
            if projection is None:  # the lens does not change, so it is read from the device once
                intrinsics = camera.data.intrinsic_matrices.torch[0].detach().cpu().numpy()
                near, far = camera.cfg.spawn.clipping_range
                projection = np.zeros((4, 4))
                projection[0, 0] = 2.0 * intrinsics[0, 0] / width
                projection[1, 1] = 2.0 * intrinsics[1, 1] / height
                projection[2, 2] = -(far + near) / (far - near)
                projection[2, 3] = -2.0 * far * near / (far - near)
                projection[3, 2] = -1.0
                self._projections[id(view)] = projection
            # The sensor's pose is the one the renderer used; the snapshot takes the world-to-camera matrix, with the
            # camera looking along -Z and Y up (the OpenGL convention). One device read for position and rotation.
            pose = torch.cat([camera.data.pos_w.torch[:1], camera.data.quat_w_opengl.torch[:1]], dim=1).cpu()
            camera_to_world = np.eye(4)
            camera_to_world[:3, :3] = matrix_from_quat(pose[:, 3:]).numpy()[0]
            camera_to_world[:3, 3] = pose[0, :3].numpy()
            snapshot = CameraSnapshot(np.linalg.inv(camera_to_world), projection, width, height, 1.0)
        except Exception:  # noqa: BLE001 - without calibration the image simply shows no gizmo
            logger.debug("[IsaacSimVisualizer] No camera calibration for the gizmo.", exc_info=True)
            return None, ()
        transforms = []
        for paths in selections:
            try:
                matrices = {path: world(path) for path in paths}
                transforms.extend((path, matrix.reshape(-1)) for path, matrix in matrices.items())
                frame = self._opener._world.authoring.selection_frame(list(paths), matrices)
                transforms.append((frame["pivot_key"], np.asarray(frame["matrix"], dtype=float).reshape(-1)))
            except Exception:  # noqa: BLE001 - a selection that cannot be framed shows no gizmo
                logger.debug("[IsaacSimVisualizer] A selection could not be framed.", exc_info=True)
                continue
        return snapshot, tuple(dict(transforms).items())

    def _register_sources(self) -> None:
        """Offer every tracking camera and scene sensor as a viewport source, streamed as the sensor renders it.

        Clients open one from ``Viewport > Viewport from source``. The sensors' own poses stay Isaac Lab's, so these
        viewports only display.
        """
        for source_id, label in self._source_labels().items():
            self._register_source(source_id, label)

    def _source_labels(self) -> dict[str, str]:
        """Name each camera source: the tracking cameras, numbered if several, then ``Sensor - <prim name>``."""
        tracking = [source for source in self._sources if source in self._followers]
        return {
            source: (
                (f"Tracking Camera {tracking.index(source) + 1}" if len(tracking) > 1 else "Tracking Camera")
                if source in self._followers
                else f"Sensor - {_camera_path(view).rsplit('/', 1)[-1]}"
            )
            for source, view in self._sources.items()
        }

    def _register_source(self, source_id: str, label: str) -> None:
        """Offer one source of Isaac Lab's images to the host's clients, and track whether a client shows it."""
        from isaacsim.viewports.adapters import CallbackSource, Viewport

        frames = self._opener.frames
        self._visible[source_id] = False

        def demand(*, visible: bool, width: int, height: int) -> None:
            self._visible[source_id] = visible

        source = CallbackSource(lambda: frames.latest(source_id), demand=demand, memory=frames.memory)
        viewport = Viewport(source, source_id=source_id, label=label)
        viewport.register(self._host.viewport_manager)
        self._resources.callback(viewport.unregister)
        self._resources.callback(viewport.close)

    def offers_sensor_channels(self) -> bool:
        """Each sensor is its own viewport source with a Channel choice in the Controls tab."""
        return True

    def requires_marker_dispatch(self) -> bool:
        """Return whether the markers are drawn on the next step: a client shows a viewport and a render is due."""
        if self._opener is None or self._rendering_paused or not self.cfg.enable_markers:
            return False
        return time.monotonic() >= self._next_render and bool(self._opener.enabled or any(self._visible.values()))

    def is_rendering_paused(self) -> bool:
        """Return whether the viewports keep their last frame while the simulation runs on."""
        return self._rendering_paused

    def set_rendering_paused(self, paused: bool) -> None:
        """Hold or resume the viewports' images without touching the simulation.

        While paused the host still applies its commands, but Isaac Lab renders and publishes no frames, which also
        frees the renderer. The simulation is paused and resumed with the viewer's own Pause button.

        Args:
            paused: Whether to hold the current images.
        """
        self._resume_rendering = self._rendering_paused and not paused
        self._rendering_paused = paused

    def _toggle_contacts(self, request: Any) -> dict[str, bool]:
        """Handle the client's contacts button, on the host's thread."""
        return {"shown": self._contacts.toggle()}

    def _toggle_rendering(self, request: Any) -> dict[str, bool]:
        """Handle the client's rendering button."""
        self.set_rendering_paused(not self._rendering_paused)
        return {"paused": self._rendering_paused}

    def _play(self) -> None:
        """Put the viewer's transport controls in Playing."""
        from isaacsim.application.host import Command, TimeTarget

        self._host.inbox.submit(Command(verb="play", args={}, time_target=TimeTarget.immediate()))

    def is_training_paused(self) -> bool:
        """Return whether the viewer's Pause holds Isaac Lab's loop; each Step lets one simulation step through."""
        if self._host is None or self._opener is None:
            return False
        if not self._host_paused():
            self._opener.clear_steps()
            return False
        return not self._opener.take_step()

    def _host_paused(self) -> bool:
        """Return whether the host's transport controls are paused."""
        return self._host is not None and self._host.simulation.run_state.value == "paused"

    def supports_markers(self) -> bool:
        """Return whether visualization markers are drawn."""
        return self.cfg.enable_markers

    def step(self, dt: float) -> None:
        """Apply the viewer's commands and stream its viewports.

        Args:
            dt: Simulation time-step in seconds.
        """
        if not self._is_initialized or not self._running:
            return
        self._sim_time += dt
        if self._opener.take_reset():
            # The viewer's Stop resets the environments, which then keep running.
            self._reset_requested = True
            self._play()
        self._controls.apply()
        self._render_frame()
        if dt == 0.0 and self._host_paused():
            # Isaac Lab calls this in a loop while the viewer is paused; keep serving the viewer without spinning.
            time.sleep(0.002)

    def is_running(self) -> bool:
        """Return whether the viewer is still open; closing the desktop window ends it."""
        if self._desktop is not None and self._desktop.returncode is not None:
            self._running = False
        return self._running

    def close(self) -> None:
        """Stop the host and remove the exported scene; the scene cameras keep their renderer."""
        if self._is_closed:
            return
        try:
            self._resources.close()
        finally:
            self._running = False
            self._host = self._desktop = self._opener = None
            self._viewports.clear()
            super().close()
