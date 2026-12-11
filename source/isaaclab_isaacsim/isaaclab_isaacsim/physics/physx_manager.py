# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PhysX Manager for Isaac Lab.

This module manages PhysX physics simulation lifecycle, configuration, callbacks, and physics views.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import time
import warnings
from collections.abc import Callable, Sequence
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
import warp as wp

import carb
import omni.kit.app
import omni.physics.tensors
import omni.physx
import omni.timeline
import omni.usd
import usdrt
from pxr import Sdf, Tf, Usd, UsdPhysics, UsdUtils

try:
    from usdrt import hierarchy
except ImportError:
    hierarchy = None

import isaaclab.sim as sim_utils
from isaaclab import cloner
from isaaclab.physics import CallbackHandle, PhysicsEvent, PhysicsManager
from isaaclab.scene_data import SceneDataBackend, SceneDataFormat
from isaaclab.scene_data.deformable_discovery import (
    deformable_geometry_batches,
    deformable_prototypes,
    expand_deformable_entries,
)
from isaaclab.sim.schemas.schemas import _setup_omniphysics_deformable_body
from isaaclab.utils import to_dict
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.utils.string import to_camel_case

from isaaclab_isaacsim.cloner import PhysxReplicateContext

from .physx_manager_cfg import PhysxBackendCfg

if TYPE_CHECKING:
    from isaaclab.scene_data.deformable_discovery import DeformableStageEntry
    from isaaclab.sim.simulation_context import SimulationContext

    from .physx_manager_cfg import PhysxCfg

__all__ = ["IsaacEvents", "PhysxManager"]

logger = logging.getLogger(__name__)

_PHYSX_INVERT_COLLISION_GROUPS = "physxScene:invertCollisionGroupFilter"
"""PhysX scene attribute that reads every collision group's filtered groups as an allow-list."""


class IsaacEvents(Enum):
    """Events dispatched during simulation lifecycle.

    Note: This enum is kept for backward compatibility. New code should use
    PhysicsEvent from backend_manager for cross-backend compatibility.
    """

    PHYSICS_WARMUP = "isaac.physics_warmup"
    SIMULATION_VIEW_CREATED = "isaac.simulation_view_created"
    PHYSICS_READY = "isaac.physics_ready"
    POST_RESET = "isaac.post_reset"
    PRIM_DELETION = "isaac.prim_deletion"
    PRE_PHYSICS_STEP = "isaac.pre_physics_step"
    POST_PHYSICS_STEP = "isaac.post_physics_step"
    TIMELINE_STOP = "isaac.timeline_stop"


_PHYSICS_EVENT_TO_ISAAC_EVENT: dict[PhysicsEvent, IsaacEvents] = {
    PhysicsEvent.MODEL_INIT: IsaacEvents.PHYSICS_WARMUP,
    PhysicsEvent.PHYSICS_READY: IsaacEvents.PHYSICS_READY,
    PhysicsEvent.STOP: IsaacEvents.TIMELINE_STOP,
}
_PHYSICS_EVENT_VALUE_TO_ISAAC_EVENT: dict[str, IsaacEvents] = {
    event.value: isaac_event for event, isaac_event in _PHYSICS_EVENT_TO_ISAAC_EVENT.items()
}


class AnimationRecorder:
    """Handles animation recording using PhysX PVD interface."""

    def __init__(self, sim_context: SimulationContext):
        self._sim = sim_context
        self._enabled = bool(sim_context.get_setting("/isaaclab/anim_recording/enabled"))
        self._started_at: float | None = None
        self._physx_pvd = None

        if self._enabled:
            self._start_time = sim_context.get_setting("/isaaclab/anim_recording/start_time")
            self._stop_time = sim_context.get_setting("/isaaclab/anim_recording/stop_time")
            self._setup_output_dir()

    def _setup_output_dir(self) -> None:
        """Initialize recording directory and PVD interface."""
        from omni.physxpvd.bindings import _physxPvd

        repo_path = os.path.join(carb.tokens.get_tokens_interface().resolve("${app}"), "..")
        timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        self._output_dir = os.path.join(repo_path, "anim_recordings", timestamp).replace("\\", "/").rstrip("/") + "/"
        os.makedirs(self._output_dir, exist_ok=True)

        self._physx_pvd = _physxPvd.acquire_physx_pvd_interface()
        self._sim.set_setting("/persistent/physics/omniPvdOvdRecordingDirectory", self._output_dir)
        self._sim.set_setting("/physics/omniPvdOutputEnabled", True)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def update(self) -> bool:
        """Update recording state. Returns True if recording finished."""
        if not self._enabled:
            return False
        if self._started_at is None:
            self._started_at = time.time()
        if time.time() - self._started_at > self._stop_time:
            self._finish()
            return True
        return False

    def _finish(self) -> None:
        """Finalize and export the recording."""
        logger.warning("[AnimationRecorder] Finishing recording. This may take a few minutes.")

        physx = omni.physx.get_physx_simulation_interface()
        physx.detach_stage()

        stage_path = os.path.join(self._output_dir, "stage_simulation.usdc")
        sim_utils.save_stage(stage_path, save_and_reload_in_place=False)

        ovd_files = [f for f in glob.glob(os.path.join(self._output_dir, "*.ovd")) if not f.endswith("tmp.ovd")]
        if ovd_files and self._physx_pvd:
            input_ovd = max(ovd_files, key=os.path.getctime)
            self._physx_pvd.ovd_to_usd_over_with_layer_creation(
                input_ovd,
                stage_path,
                self._output_dir,
                "baked_animation_recording.usda",
                self._start_time,
                self._stop_time,
                True,
                False,
            )
            self._update_usda_start_time(os.path.join(self._output_dir, "baked_animation_recording.usda"))

        self._sim.set_setting("/physics/omniPvdOutputEnabled", False)

    def _update_usda_start_time(self, file_path: str) -> None:
        """Patch the start time in the exported USDA file."""
        with open(file_path) as f:
            content = f.read()
        match = re.search(r"timeCodesPerSecond\s*=\s*(\d+)", content)
        if match:
            fps = int(match.group(1))
            new_start = int(self._start_time * fps)
            content = re.sub(r"startTimeCode\s*=\s*\d+", f"startTimeCode = {new_start}", content)
            with open(file_path, "w") as f:
                f.write(content)


class PhysxBackend:
    """Own the native PhysX tensor view shared by physics and scene data."""

    def __init__(self, cfg: PhysxBackendCfg):
        self.simulation_view = omni.physics.tensors.create_simulation_view("warp", stage_id=cfg.stage_id)
        self.simulation_view.set_subspace_roots("/")

    def close(self) -> None:
        """Invalidate the native tensor view once and release its handle."""
        if self.simulation_view is not None:
            self.simulation_view.invalidate()
            self.simulation_view = None


class PhysxSceneDataBackend(SceneDataBackend):
    backend: PhysxBackend | None
    """Borrowed native resource; its lifetime belongs to the simulation registry."""

    def __init__(self, manager):
        self._manager = manager
        self._transforms = TimestampedBuffer(SceneDataFormat.Transform())
        self.transforms_timestamp = 0
        self.geometry_timestamp = 0
        self.clear()

    def clear(self) -> None:
        """Drop the native binding and its derived views after simulation stops."""
        self.backend = None
        self._rigid_body_view: omni.physics.tensors.RigidBodyView | None = None
        self._deformable_bindings: list[tuple[Any, list]] | None = None
        self._transforms.data.transforms = None
        self.transforms_timestamp += 1
        self.geometry_timestamp += 1
        self._fabric_timestamp = -1
        self._geometry = TimestampedBuffer()
        self._fabric_transforms = SceneDataFormat.FabricMatrix44()
        self._fabric_selection = None
        self._fabric_hierarchy = None
        self._fabric_points = SceneDataFormat.FabricPoints()
        self._fabric_points_selection = None

    def get_rigid_body_view(self) -> omni.physics.tensors.RigidBodyView | None:
        """Return the native body selection bound during initialization."""
        return self._rigid_body_view

    def _setup_deformable_geometry(self, entries: Sequence[DeformableStageEntry]) -> None:
        """Bind exact visual mesh paths directly to padded native nodal buffers."""
        bindings = []
        for deformable_type in ("volume", "surface"):
            declared = [entry for entry in entries if entry.deformable_type == deformable_type]
            if not declared:
                continue
            paths = [entry.root_path for entry in declared]
            if deformable_type == "volume":
                view = self.backend.simulation_view.create_volume_deformable_body_view(paths)
            else:
                view = self.backend.simulation_view.create_surface_deformable_body_view(paths)
            by_path = {path: entry for entry in declared for path in (entry.root_path, entry.sim_mesh_path)}
            ordered = [by_path[path] for path in view.prim_paths]
            if sorted(entry.root_path for entry in ordered) != sorted(paths):
                raise RuntimeError("PhysX deformable view does not cover the declared clone-plan entries.")
            counts = np.asarray([entry.vertex_count for entry in ordered], dtype=np.int32)
            if np.any(counts > view.max_simulation_nodes_per_body):
                raise RuntimeError("PhysX deformable node capacity is smaller than the clone plan requires.")
            native_offsets = np.arange(view.count) * view.max_simulation_nodes_per_body
            batches = deformable_geometry_batches(ordered, native_offsets, device=str(self._manager._device))
            bindings.append((view, batches))
        self._deformable_bindings = bindings
        self._geometry = TimestampedBuffer([batch for _, batches in bindings for batch in batches])

    @property
    def native_geometry_formats(self) -> tuple[Any, ...]:
        """Expose initialized geometry formats, including native Fabric points when available.

        Raises:
            RuntimeError: If scene geometry was not initialized from a clone plan.
        """
        if self._geometry.data is None:
            raise RuntimeError("Declare and replicate a ClonePlan before requesting scene geometry.")
        formats = tuple(dict.fromkeys(batch[0]._cls for batch in self._geometry.data))
        return (*formats, SceneDataFormat.FabricPoints) if self._manager._fabric is not None else formats

    def get_geometry_batches(self, output_format: Any = SceneDataFormat.Points) -> Any:
        """Publish padded native nodes or native Fabric points without an intermediate copy.

        Raises:
            RuntimeError: If scene geometry was not initialized from a clone plan.
        """
        if self._geometry.data is None:
            raise RuntimeError("Declare and replicate a ClonePlan before requesting scene geometry.")
        if output_format is SceneDataFormat.FabricPoints and self._manager._fabric is not None:
            self._update_fabric()
            if self._fabric_points_selection is None:
                stage = usdrt.Usd.Stage.Attach(self._manager._stage_id)
                for _, batches in self._deformable_bindings:
                    for _, paths in batches:
                        for path in paths:
                            prim = stage.GetPrimAtPath(path)
                            prim.CreateAttribute("isaaclab:geometry", usdrt.Sdf.ValueTypeNames.Bool, True).Set(True)
                self._fabric_points_selection = stage.SelectPrims(
                    require_attrs=[
                        (usdrt.Sdf.ValueTypeNames.Point3fArray, "points", usdrt.Usd.Access.Read),
                        (usdrt.Sdf.ValueTypeNames.Bool, "isaaclab:geometry", usdrt.Usd.Access.Read),
                    ],
                    device=str(self._manager._device),
                )
            if self._fabric_points_selection.PrepareForReuse() or self._fabric_points.points is None:
                self._fabric_points.points = wp.fabricarrayarray(data=self._fabric_points_selection, attrib="points")
                self.geometry_timestamp += 1
                self._fabric_timestamp = (self.transforms_timestamp, self.geometry_timestamp)
            return [(self._fabric_points, {})]
        if self._geometry.timestamp != self.geometry_timestamp:
            for view, batches in self._deformable_bindings:
                points = view.get_simulation_nodal_positions().view(wp.vec3f).flatten()
                for publication, _ in batches:
                    publication.points = points
            self._geometry.timestamp = self.geometry_timestamp
        return self._geometry.data

    def _update_fabric(self) -> None:
        """Refresh the native stage once when either poses or geometry changed."""
        self._manager.pre_render()
        timestamp = (self.transforms_timestamp, self.geometry_timestamp)
        if self._fabric_timestamp != timestamp:
            # On-demand capture disables continuous Fabric transform writes, which also gates this refresh.
            sim = self._manager._sim
            continuous = bool(sim.get_setting("/physics/fabricUpdateTransformations"))
            if not continuous:
                sim.set_setting("/physics/fabricUpdateTransformations", True)
            try:
                self._manager._fabric.force_update(0.0, 0.0)
                if self._fabric_hierarchy is None and hierarchy is not None:
                    stage = usdrt.Usd.Stage.Attach(self._manager._stage_id)
                    self._fabric_hierarchy = hierarchy.IFabricHierarchy().get_fabric_hierarchy(
                        stage.GetFabricId(), stage.GetStageIdAsStageId()
                    )
                if self._fabric_hierarchy is not None:
                    self._fabric_hierarchy.update_world_xforms()
            finally:
                if not continuous:
                    sim.set_setting("/physics/fabricUpdateTransformations", False)
            self._fabric_timestamp = timestamp

    @property
    def native_transform_formats(self) -> tuple[Any, ...]:
        """Native pose formats available without extracting or converting body state."""
        if self._manager._fabric is not None:
            return SceneDataFormat.Transform, SceneDataFormat.FabricMatrix44
        return (SceneDataFormat.Transform,)

    @property
    def transforms(self) -> SceneDataFormat.Transform:
        """Publish native rigid-body poses [m, xyzw]."""
        self._manager.pre_render()
        if self._transforms.timestamp != self.transforms_timestamp and (view := self.get_rigid_body_view()):
            self._transforms.data.transforms = view.get_transforms().view(wp.transformf)
            self._transforms.timestamp = self.transforms_timestamp
        return self._transforms.data

    @property
    def transform_count(self) -> int:
        """Return the number of rigid body transforms in the PhysX sim."""
        if view := self.get_rigid_body_view():
            return view.count
        return 0

    @property
    def transform_paths(self) -> list[str]:
        """Return the prim paths for each rigid body transform."""
        if view := self.get_rigid_body_view():
            return list(view.prim_paths)
        return []

    def get_transforms(self, output_format: Any) -> SceneDataFormat.Transform | SceneDataFormat.FabricMatrix44:
        """Publish the requested native representation, refreshing only that representation."""
        if output_format is not SceneDataFormat.FabricMatrix44 or self._manager._fabric is None:
            return self.transforms
        self._update_fabric()
        if self._fabric_selection is None:
            stage = usdrt.Usd.Stage.Attach(self._manager._stage_id)
            self._fabric_selection = stage.SelectPrims(
                require_applied_schemas=["PhysicsRigidBodyAPI"],
                require_attrs=[(usdrt.Sdf.ValueTypeNames.Matrix4d, "omni:fabric:worldMatrix", usdrt.Usd.Access.Read)],
                device=str(self._manager._device),
            )
        if self._fabric_selection.PrepareForReuse() or self._fabric_transforms.matrices is None:
            self._fabric_transforms.matrices = wp.fabricarray(self._fabric_selection, "omni:fabric:worldMatrix")
            self.transforms_timestamp += 1
        self._fabric_timestamp = (self.transforms_timestamp, self.geometry_timestamp)
        return self._fabric_transforms


class PhysxManager(PhysicsManager):
    """Manages PhysX physics simulation lifecycle.

    Lifecycle: initialize() -> reset() -> step() (repeated) -> close()
    """

    def __init__(self, cfg: PhysxCfg):
        super().__init__(cfg)
        self._cfg: PhysxCfg = cfg
        self._timeline: omni.timeline.ITimeline = omni.timeline.get_timeline_interface()
        self._event_bus: carb.eventdispatcher.IEventDispatcher = carb.eventdispatcher.get_eventdispatcher()
        self._scene_data_backend: PhysxSceneDataBackend | None = None
        self.kinematics_dirty: bool = False
        self.backend: PhysxBackend | None = None
        """Native resource borrowed from the context registry after warmup."""
        self._warmup_needed: bool = True
        self._view_created: bool = False
        self._assets_loaded: bool = True
        self._stage_id: int = -1
        self._prim_deletion_notice: Tf.Notice.Listener | None = None
        self._subscriptions: dict[str, Any] = {}
        self._fabric: Any = None
        self._anim_recorder: AnimationRecorder | None = None
        self._callback_exception: Exception | None = None
        self._gpu_articulation_aliasing_tally: dict[int, dict[str, tuple[int, int]]] = {}
        self._gpu_articulation_aliasing_warning_logged: set[int] = set()
        self._simulation_manager_interface = self._SimManagerStub()
        self._message_bus = self._event_bus
        self._physics_scene_apis: dict[str, Any] = {}

    backend_name = "physx"

    clone_context_type = PhysxReplicateContext

    supports_anim_recording: ClassVar[bool] = True

    class _SimManagerStub:
        """No-op stub for Isaac Sim APIs expecting simulation_manager_interface."""

        def reset(self) -> None:
            pass

        def get_simulation_time(self) -> float:
            return omni.physx.get_physx_interface().get_simulation_time()

        def is_simulating(self) -> bool:
            return omni.physx.get_physx_interface().is_simulating()

        def __getattr__(self, name: str) -> Callable[..., Any]:
            return lambda *a, **kw: None

    def apply_collision_filter(self, plan, policy) -> None:
        from isaaclab.physics import usd_collision_filter  # noqa: PLC0415

        stage, scene_path = self._sim.stage, self._sim.cfg.physics_prim_path
        cause = usd_collision_filter.requires_collider_groups(stage, plan, policy)
        if cause is None:
            usd_collision_filter.author_environment_isolation(stage, scene_path, plan, _PHYSX_INVERT_COLLISION_GROUPS)
            return
        logger.warning("%s disables native PhysX replication, which slows startup.", cause)
        # PhysX parses the compiled per-collider groups from USD, so copy destinations only native replication creates.
        missing = usd_collision_filter.assets_missing_usd_destinations(stage, plan)
        if missing:
            cloner.UsdReplicateContext(self._sim).replicate(plan, missing)
        usd_collision_filter.author_collider_groups(stage, scene_path, plan, policy, _PHYSX_INVERT_COLLISION_GROUPS)

    def initialize(self, sim_context: SimulationContext) -> None:
        """Initialize the physics manager."""
        from isaaclab_isaacsim import _patch_isaacsim_simulation_manager, _subscribe_to_simulation_manager_enable

        _subscribe_to_simulation_manager_enable()
        _patch_isaacsim_simulation_manager(self)

        from isaaclab.sim.utils.stage import get_current_stage_id

        super().initialize(sim_context)
        self._stage_id = get_current_stage_id()
        self._watch_prim_deletions(sim_context.stage)

        self._setup_subscriptions()
        self._configure_physics()
        self._load_fabric()
        self._anim_recorder = AnimationRecorder(sim_context)
        self._scene_data_backend = PhysxSceneDataBackend(self)
        self.kinematics_dirty = False

        # force update cycle to apply dt
        sim = self._sim
        sim.set_setting("/app/player/playSimulations", False)  # type: ignore[union-attr]
        omni.kit.app.get_app().update()
        sim.set_setting("/app/player/playSimulations", True)  # type: ignore[union-attr]

        # Register the headless video pump as a render callback so it fires after each
        # visualizer step without depending on the now-deleted recording_hooks module.
        from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import (  # noqa: PLC0415
            pump_kit_app_for_headless_video_render_if_needed,
        )

        _sim = self._sim
        _sim.add_render_callback(
            "physx_headless_video_pump", lambda _: pump_kit_app_for_headless_video_render_if_needed(_sim), order=-10
        )

    @classmethod
    def fix_articulation_root(cls, articulation_prim: Any, stage: Any = None) -> Any:
        """Fix and normalize an articulation root for the PhysX parser."""
        root = super().fix_articulation_root(articulation_prim, stage)
        if root.HasAPI(UsdPhysics.RigidBodyAPI):
            return cls.relocate_articulation_root(
                root,
                companion_schema="PhysxArticulationAPI",
                companion_namespace="physxArticulation",
            )
        return root

    @classmethod
    def setup_deformable_body(cls, prim: Any, deformable_type: str, sim_mesh_prim: Any, vis_mesh_prim: Any) -> None:
        """Apply the OmniPhysics deformable anchor APIs, rest state, and bind pose."""
        # the OmniPhysics deformable schemas are shared with the OvPhysX backend
        _setup_omniphysics_deformable_body(prim, deformable_type, sim_mesh_prim, vis_mesh_prim)

    def reset(self, soft: bool = False) -> None:
        """Reset the physics simulation."""
        if not soft:
            # Ensure views are created (warmup only happens once per stage)
            if self.backend is None:
                self._warmup_and_create_views()
            # Deterministic lifecycle dispatch for backend-agnostic callbacks.
            # This avoids relying on asynchronous event-bus ordering during env construction.
            self.dispatch_event(PhysicsEvent.PHYSICS_READY, payload={})
            # Legacy IsaacEvents dispatch for callbacks registered directly on IsaacEvents.
            self._event_bus.dispatch_event(IsaacEvents.PHYSICS_READY.value, payload={})

        device = self._device
        if "cuda" in device:
            torch.cuda.set_device(device)

        if self.backend is not None:
            self.backend.simulation_view._backend.initialize_kinematic_bodies()

        self.invalidate_transforms(kinematics=True)
        self._scene_data_backend.geometry_timestamp += 1
        self.raise_callback_exception_if_any()

    def forward(self) -> None:
        """Update articulation kinematics and fabric for rendering."""
        sim = self._sim
        if sim is not None and sim.is_playing():
            self.update_kinematics()
        self.invalidate_transforms()
        self._scene_data_backend.geometry_timestamp += 1
        if self._fabric is not None:
            self._scene_data_backend.get_transforms(SceneDataFormat.FabricMatrix44)

    def invalidate_transforms(self, *, kinematics: bool = False) -> None:
        """Invalidate both native pose representations after writes; defer FK when needed."""
        self.kinematics_dirty |= kinematics
        self._scene_data_backend.transforms_timestamp += 1

    def pre_render(self) -> None:
        """Complete pending pose writes before SDP publishes articulation transforms."""
        self.update_kinematics()

    def update_kinematics(self) -> None:
        """Update dirty articulation kinematics without publishing or rendering."""
        if not self.kinematics_dirty:
            return
        if self.backend is not None:
            self.backend.simulation_view.update_articulations_kinematic()
            self.kinematics_dirty = False

    def get_scene_data_backend(self) -> SceneDataBackend:
        """Return the SceneDataBackend for the SceneDataProvider."""
        return self._scene_data_backend

    def video_capture_backend(self) -> str:
        """Kit/Replicator perspective video capture."""
        return "kit"

    def step(self) -> int:
        """Step the physics simulation."""
        sim = self._sim
        if sim is None:
            return 0

        if self._anim_recorder and self._anim_recorder.enabled and self._anim_recorder.update():
            logger.warning("Animation recording finished. Shutting down.")
            omni.kit.app.get_app().shutdown()
            return 0

        physx_sim = omni.physx.get_physx_simulation_interface()
        physx_sim.simulate(sim.cfg.dt, 0.0)
        physx_sim.fetch_results()
        self.kinematics_dirty = False
        self.invalidate_transforms()
        self._scene_data_backend.geometry_timestamp += 1
        device = self._device
        if "cuda" in device:
            torch.cuda.set_device(device)

        self.raise_callback_exception_if_any()
        return 1

    def play(self) -> None:
        """Start or resume the timeline."""
        # Pause/resume still needs Fabric's stage reattach to unfreeze visuals (#4279).
        # Reattaching on initial play hides GPU tensor reset poses until a physics step,
        # so the first camera frame shows the spawn pose. A zero-step reset immediately
        # after resume remains affected by the same Fabric limitation.
        starting = self._timeline.is_stopped()
        resuming = not self._timeline.is_playing() and not starting
        self._timeline.play()
        # Pump events so timeline callbacks fire synchronously
        omni.kit.app.get_app().update()
        if starting:
            # Let the initial Fabric stage sync settle before callers write camera poses;
            # otherwise the first physics step can restore a cloned camera's authored pose.
            omni.kit.app.get_app().update()
        if resuming:
            self._sync_fabric_after_resume()

    def pause(self) -> None:
        """Pause the timeline."""
        self._timeline.pause()
        # Pump events so timeline callbacks fire synchronously
        omni.kit.app.get_app().update()

    def stop(self) -> None:
        """Stop the timeline."""
        self._timeline.stop()
        # Pump events so timeline callbacks fire synchronously
        omni.kit.app.get_app().update()

    def wait_for_playing(self) -> None:
        """Block until the timeline is playing, keeping the GUI responsive.

        After resume, forces a fabric re-sync so articulation meshes unfreeze.
        See: https://github.com/isaac-sim/IsaacLab/issues/4279
        """
        if self._timeline.is_playing():
            return
        app = omni.kit.app.get_app()
        while not self._timeline.is_playing():
            app.update()
            if self._timeline.is_stopped():
                break
        self._sync_fabric_after_resume()

    def _sync_fabric_after_resume(self) -> None:
        """Force Fabric to show current articulation transforms after timeline resume."""
        if self._timeline.is_stopped():
            return
        # detach/attach resets the FabricManager, then immediately push current
        # poses so the first render after resume shows correct state.
        self._re_sync_fabric()
        if self.backend is not None:
            self.backend.simulation_view.update_articulations_kinematic()
            self.kinematics_dirty = False
        if self._fabric is not None:
            self._fabric.force_update(0.0, 0.0)

    def close(self) -> None:
        """Clean up physics resources."""
        self._watch_prim_deletions(None)
        # Detach PhysX from the stage FIRST to prevent shape/actor cleanup errors
        # This disconnects PhysX from USD before any deletion events are fired
        if physx_sim := omni.physx.get_physx_simulation_interface():
            physx_sim.detach_stage()
            # Pump the app to flush pending PhysX cleanup operations
            omni.kit.app.get_app().update()

        # Now invalidate views (they're already disconnected from PhysX)
        self._invalidate_views()
        self._subscriptions.clear()

        # Notify listeners that prims are being deleted (safe now since PhysX is detached)
        self._event_bus.dispatch_event(IsaacEvents.PRIM_DELETION.value, payload={"prim_path": "/"})

        self._fabric = None
        self._anim_recorder = None
        self._warmup_needed = True
        self._assets_loaded = True
        self._callback_exception = None
        self.kinematics_dirty = False

        super().close()

    def get_physics_sim_view(self) -> omni.physics.tensors.SimulationView | None:
        return None if self.backend is None else self.backend.simulation_view

    def get_gravity(self) -> tuple[float, float, float]:
        """Return the world-frame gravity vector [m/s^2] currently applied to the scene.

        Raises:
            RuntimeError: If the PhysX simulation view has not been initialized.
        """
        physics_sim_view = self.get_physics_sim_view()
        if physics_sim_view is None:
            raise RuntimeError("PhysxManager has not been initialized yet.")
        return tuple(physics_sim_view.get_gravity())

    def set_gravity(self, gravity: tuple[float, float, float]) -> None:
        """Set the scene-wide gravity vector through the PhysX simulation view [m/s^2].

        Args:
            gravity: World-frame gravity vector [m/s^2].

        Raises:
            RuntimeError: If the PhysX simulation view has not been initialized.
        """
        physics_sim_view = self.get_physics_sim_view()
        if physics_sim_view is None:
            raise RuntimeError("PhysxManager has not been initialized yet.")
        physics_sim_view.set_gravity(carb.Float3(*gravity))

    def get_physics_sim_device(self) -> str:
        """Get the physics simulation device (Isaac Sim compatibility alias)."""
        return self.get_device()

    def assets_loading(self) -> bool:
        return not self._assets_loaded

    def store_callback_exception(self, exception: Exception) -> None:
        """Store an exception from a callback to be raised later.

        Omniverse event systems catch exceptions internally. Use this to store
        exceptions that should be surfaced after the event dispatch completes.
        """
        if self._callback_exception is None:
            self._callback_exception = exception

    def raise_callback_exception_if_any(self) -> None:
        """Raise any stored callback exception and clear it.

        Call this after operations that may trigger callbacks (reset, step, etc.)
        to propagate exceptions from Omniverse event callbacks.
        """
        if self._callback_exception is not None:
            exc = self._callback_exception
            self._callback_exception = None
            raise exc

    def register_callback(
        self,
        callback: Callable,
        event: PhysicsEvent | IsaacEvents,
        order: int = 0,
        name: str | None = None,
        wrap_weak_ref: bool = True,
    ) -> CallbackHandle:
        """Register a callback. Accepts both PhysicsEvent and IsaacEvents."""
        if isinstance(event, IsaacEvents):
            cid = self._callback_id
            self._callback_id += 1
            cb = self._wrap_weak_ref(callback) if wrap_weak_ref else callback
            sub = self._subscribe_isaac(cb, event, order, name)
            self._callbacks[cid] = (event, cb, order, name, sub)
            return CallbackHandle(cid, self)
        return super().register_callback(callback, event, order, name, wrap_weak_ref)

    def _subscribe_to_event(
        self, callback_id: int, callback: Callable, event: PhysicsEvent, order: int, name: str | None
    ) -> Any:
        """Subscribe to PhysX events. Maps PhysicsEvent → IsaacEvents."""
        isaac_event = _PHYSICS_EVENT_TO_ISAAC_EVENT.get(event)
        if isaac_event is None:
            isaac_event = _PHYSICS_EVENT_VALUE_TO_ISAAC_EVENT.get(getattr(event, "value", event))
        return self._subscribe_isaac(callback, isaac_event, order, name) if isaac_event else None

    def _unsubscribe_from_event(self, callback_id: int, event: PhysicsEvent | IsaacEvents, subscription: Any) -> None:
        """Unsubscribe from PhysX/Isaac events."""
        if subscription is not None and hasattr(subscription, "unsubscribe"):
            subscription.unsubscribe()

    def _subscribe_isaac(self, callback: Callable, event: IsaacEvents, order: int, name: str | None) -> Any:
        """Subscribe to an IsaacEvents event."""
        if event in (
            IsaacEvents.PHYSICS_WARMUP,
            IsaacEvents.PHYSICS_READY,
            IsaacEvents.POST_RESET,
            IsaacEvents.SIMULATION_VIEW_CREATED,
            IsaacEvents.PRIM_DELETION,
        ):
            return self._event_bus.observe_event(event_name=event.value, order=order, on_event=callback)
        elif event in (IsaacEvents.PRE_PHYSICS_STEP, IsaacEvents.POST_PHYSICS_STEP):
            return omni.physx.get_physx_interface().subscribe_physics_on_step_events(
                lambda dt: callback(dt) if self._view_created else None,
                pre_step=event == IsaacEvents.PRE_PHYSICS_STEP,
                order=order,
            )
        elif event == IsaacEvents.TIMELINE_STOP:
            return self._timeline.get_timeline_event_stream().create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.STOP), callback, order=order, name=name
            )
        return None

    def _setup_subscriptions(self) -> None:
        """Subscribe to timeline events."""
        if "play" in self._subscriptions:
            return
        stream = self._timeline.get_timeline_event_stream()
        self._subscriptions["play"] = stream.create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.PLAY), self._on_play
        )
        self._subscriptions["stop"] = stream.create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.STOP), self._on_stop
        )
        if "stage_open" not in self._subscriptions:
            ctx = omni.usd.get_context()
            self._subscriptions["stage_open"] = self._event_bus.observe_event(
                event_name=ctx.stage_event_name(omni.usd.StageEventType.OPENED), on_event=self._on_stage_open
            )

    def _configure_physics(self) -> None:
        """Apply all physics settings."""
        # Access base class variables since that's where initialize() sets them
        sim = self._sim
        cfg = self._cfg
        if sim is None or cfg is None:
            return

        device = sim.device

        # global settings (via SettingsManager)
        sim.set_setting("/persistent/omnihydra/useSceneGraphInstancing", True)  # type: ignore[union-attr]
        sim.set_setting("/physics/physxDispatcher", True)  # type: ignore[union-attr]
        sim.set_setting("/physics/disableContactProcessing", True)  # type: ignore[union-attr]
        sim.set_setting("/physics/collisionConeCustomGeometry", False)  # type: ignore[union-attr]
        sim.set_setting("/physics/collisionCylinderCustomGeometry", False)  # type: ignore[union-attr]
        sim.set_setting("/physics/autoPopupSimulationOutputWindow", False)  # type: ignore[union-attr]

        # device setup (set on PhysicsManager so self.get_device() works)
        is_gpu = "cuda" in device
        if is_gpu:
            parts = device.split(":")
            cuda_device = sim.get_setting("/physics/cudaDevice")  # type: ignore[union-attr]
            device_id = int(parts[1]) if len(parts) > 1 else max(0, int(cuda_device) if cuda_device is not None else 0)
            sim.set_setting("/physics/cudaDevice", device_id)  # type: ignore[union-attr]
            sim.set_setting("/physics/suppressReadback", True)  # type: ignore[union-attr]
            self._device = f"cuda:{device_id}"
        else:
            sim.set_setting("/physics/cudaDevice", -1)  # type: ignore[union-attr]
            sim.set_setting("/physics/suppressReadback", False)  # type: ignore[union-attr]
            self._device = "cpu"

        # physx scene api (use sim.cfg for shared parameters like physics_prim_path, dt, physics_material)
        # apply schema and set attributes by name
        sim_cfg = sim.cfg
        stage = sim.stage
        scene_prim = stage.GetPrimAtPath(sim_cfg.physics_prim_path)
        if "PhysxSceneAPI" not in scene_prim.GetAppliedSchemas():
            scene_prim.AddAppliedSchema("PhysxSceneAPI")

        # timestep and frame rate
        steps_per_sec = int(1.0 / sim_cfg.dt)
        sim_utils.safe_set_attribute_on_usd_prim(
            scene_prim, "physxScene:timeStepsPerSecond", steps_per_sec, camel_case=False
        )
        render_interval = max(sim_cfg.render_interval, 1)
        sim.set_setting("/persistent/simulation/minFrameRate", steps_per_sec // render_interval)  # type: ignore[union-attr]

        # gpu dynamics
        sim_utils.safe_set_attribute_on_usd_prim(
            scene_prim, "physxScene:broadphaseType", "GPU" if is_gpu else "MBP", camel_case=False
        )
        sim_utils.safe_set_attribute_on_usd_prim(scene_prim, "physxScene:enableGPUDynamics", is_gpu, camel_case=False)

        # ccd (not supported on gpu)
        enable_ccd = cfg.enable_ccd and not is_gpu
        if cfg.enable_ccd and is_gpu:
            logger.warning("CCD disabled when GPU dynamics is enabled.")
        sim_utils.safe_set_attribute_on_usd_prim(scene_prim, "physxScene:enableCCD", enable_ccd, camel_case=False)

        # solver
        sim_utils.safe_set_attribute_on_usd_prim(
            scene_prim, "physxScene:solverType", "TGS" if cfg.solver_type == 1 else "PGS", camel_case=False
        )
        scene_prim.CreateAttribute("physxScene:solveArticulationContactLast", Sdf.ValueTypeNames.Bool).Set(
            cfg.solve_articulation_contact_last
        )

        # scene query support: forward SimulationCfg value and override for GUI
        if hasattr(sim_cfg, "enable_scene_query_support"):
            cfg.enable_scene_query_support = sim_cfg.enable_scene_query_support
        if bool(sim.get_setting("/isaaclab/has_gui")):
            cfg.enable_scene_query_support = True

        # PhysX answers the backend-agnostic determinism request with enhanced determinism. An
        # explicitly enabled flag stays enabled.
        if cfg.deterministic:
            cfg.enable_enhanced_determinism = True

        # apply remaining cfg attributes to scene (physxScene:*)
        skip = {
            # generic request, translated above; PhysX has no physxScene:deterministic attribute
            "deterministic",
            "solver_type",
            "enable_ccd",
            "solve_articulation_contact_last",
            "dt",
            "device",
            "render_interval",
            "gravity",
            "physics_prim_path",
            "use_fabric",
            "physics_material",
            "class_type",
        }
        for key, value in to_dict(cfg).items():  # type: ignore
            if key not in skip:
                attr_name = "bounce_threshold" if key == "bounce_threshold_velocity" else key
                sim_utils.safe_set_attribute_on_usd_prim(
                    scene_prim,
                    f"physxScene:{to_camel_case(attr_name, 'cC')}",
                    value,
                    camel_case=False,
                )

        # default physics material (from SimulationCfg, or create default if None)
        physics_material = sim_cfg.physics_material
        if physics_material is None:
            from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg

            physics_material = RigidBodyMaterialBaseCfg()
        mat_path = f"{sim_cfg.physics_prim_path}/defaultMaterial"
        physics_material.func(mat_path, physics_material)
        sim_utils.bind_physics_material(sim_cfg.physics_prim_path, mat_path)

        # warnings
        if not cfg.enable_external_forces_every_iteration:
            warning_message = (
                "PhysxCfg.enable_external_forces_every_iteration is deprecated and will be removed in a future "
                "PhysX release. External forces are applied every iteration by default; remove this override."
            )
            if cfg.solver_type == 1:
                warning_message += " Disabling this behavior with the TGS solver may cause noisy velocities."
            warnings.warn(
                warning_message,
                DeprecationWarning,
                stacklevel=2,
            )
        if not cfg.enable_stabilization and sim_cfg.dt > 0.0333:
            logger.warning("Large timestep without stabilization may cause physics issues.")

    def _load_fabric(self) -> None:
        """Load fabric interface if enabled."""
        sim = self._sim
        cfg = self._cfg
        if sim is None or cfg is None:
            return

        use_fabric = sim.cfg.use_fabric
        ext_mgr = omni.kit.app.get_app().get_extension_manager()

        # enable/disable fabric extension
        if use_fabric:
            if not ext_mgr.is_extension_enabled("omni.physx.fabric"):
                ext_mgr.set_extension_enabled_immediate("omni.physx.fabric", True)
            from omni.physxfabric import get_physx_fabric_interface

            self._fabric = get_physx_fabric_interface()
        else:
            if ext_mgr.is_extension_enabled("omni.physx.fabric"):
                ext_mgr.set_extension_enabled_immediate("omni.physx.fabric", False)
            self._fabric = None

        # disable usd sync when fabric is enabled (via SettingsManager)
        for key in [
            "updateToUsd",
            "updateParticlesToUsd",
            "updateVelocitiesToUsd",
            "updateForceSensorsToUsd",
            "updateResidualsToUsd",
        ]:
            sim.set_setting(f"/physics/{key}", not use_fabric)  # type: ignore[union-attr]
        sim.set_setting("/isaaclab/fabric_enabled", use_fabric)  # type: ignore[union-attr]
        sim.set_setting("/physics/visualizationDisplaySimulationOutput", False)  # type: ignore[union-attr]

    def _re_sync_fabric(self) -> None:
        """Force the PhysX fabric extension to re-synchronize after a pause/resume transition.

        Starting with PhysX fabric 107.3.21 (Isaac Sim 5.1), the FabricManager skips writing
        initial articulation poses to fabric on subsequent resumes, causing articulation meshes
        to freeze visually while physics continues to run.

        The workaround detaches and re-attaches the USD stage on the fabric interface, forcing
        the FabricManager to fully reinitialize and write transforms into fabric so that Hydra
        picks them up.
        """
        if self._fabric is None:
            return
        sim = self._sim
        if sim is None:
            return
        stage = sim.stage
        if stage is None:
            return
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        if stage_id <= 0:
            return
        try:
            self._fabric.detach_stage()
        except Exception:
            logger.warning("Failed to detach fabric stage during re-sync. Articulation visuals may be stale.")
            return
        try:
            self._fabric.attach_stage(stage_id)
        except Exception:
            logger.error(
                "Could not re-attach fabric stage. Articulation visuals will be broken until next reset.",
                exc_info=True,
            )

    def _warmup_and_create_views(self) -> None:
        """Warm-start physics and create simulation views."""
        if not self._warmup_needed:
            return

        # Get stage ID first (needed for both warmup and view creation)
        from isaaclab.sim.utils.stage import get_current_stage_id

        stage_id = get_current_stage_id()

        sim = self._sim
        entries = None
        if (plan := sim.get_clone_plan()) is not None:
            env_ids = np.arange(len(plan.topology.world_prototype_layout))
            entries = expand_deformable_entries(deformable_prototypes(sim.stage, plan), plan, env_ids, plan.positions)

        is_gpu = "cuda" in self.get_device()
        # CPU PhysX must publish Fabric transforms from startup; toggling it on demand only works on GPU.
        if self._fabric is not None and not is_gpu:
            sim.set_setting("/physics/fabricUpdateTransformations", True)

        physx = omni.physx.get_physx_interface()
        physx_sim = omni.physx.get_physx_simulation_interface()

        # Both APIs load physics. Force-loading after attachment destroys and rebuilds it.
        # CPU uses the Kit bridge's implicit attachment to preserve MBP collision setup.
        if is_gpu:
            physx_sim.attach_stage(stage_id)
        else:
            physx.force_load_physics_from_usd()

        # warmup physx
        physx.start_simulation()
        physx.update_simulation(self.get_physics_dt(), 0.0)
        physx_sim.fetch_results()
        self._event_bus.dispatch_event(IsaacEvents.PHYSICS_WARMUP.value, payload={})
        self._warmup_needed = False

        if self._view_created:
            return

        # Register the complete tensor view only after PhysX has loaded the stage.
        self.backend = sim.get_or_create_backend(PhysxBackendCfg(stage_id=stage_id))
        self._scene_data_backend.backend = self.backend
        # omni.physics.tensors logs errors for an empty selection, so static scenes skip the request.
        prims = Usd.PrimRange.Stage(sim.stage, Usd.TraverseInstanceProxies())
        if any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in prims):
            view = self.backend.simulation_view.create_rigid_body_view("/**")
            # PhysX returns a wrapper with no native handle for an empty selection.
            self._scene_data_backend._rigid_body_view = view if view._backend is not None else None
            if view._backend is not None:
                # Wildcard bindings expose articulation aliases; publish the actual root-link paths.
                native = self.backend.simulation_view
                paths = view.prim_paths
                articulation_type = omni.physics.tensors.ObjectType.Articulation
                roots = [path for path in paths if native.get_object_type(path) == articulation_type]
                if roots:
                    articulations = native.create_articulation_view(roots)
                    links = (body_paths[0] for body_paths in articulations.link_paths)
                    aliases = dict(zip(articulations.prim_paths, links, strict=True))
                    self._scene_data_backend._rigid_body_view = native.create_rigid_body_view(
                        [aliases.get(path, path) for path in paths]
                    )

        # Final update after view creation
        physx.update_simulation(self.get_physics_dt(), 0.0)
        if entries is not None:
            self._scene_data_backend._setup_deformable_geometry(entries)
        self._view_created = True

        self._event_bus.dispatch_event(IsaacEvents.SIMULATION_VIEW_CREATED.value, payload={})
        self.dispatch_event(PhysicsEvent.PHYSICS_READY, payload={})
        self._event_bus.dispatch_event(IsaacEvents.PHYSICS_READY.value, payload={})

    def _invalidate_views(self) -> None:
        """Invalidate and clear simulation views."""
        self.views.clear()
        self._gpu_articulation_aliasing_tally.clear()
        self._gpu_articulation_aliasing_warning_logged.clear()
        if self._scene_data_backend is not None:
            self._scene_data_backend.clear()
        if self.backend is not None:
            self._sim.close_backend(self.backend)
            self.backend = None
        self._view_created = False

    def _on_play(self, event: Any) -> None:
        sim = self._sim
        if sim is not None and sim.get_setting("/app/player/playSimulations"):  # type: ignore[union-attr]
            self._warmup_and_create_views()

    def _on_stop(self, event: Any) -> None:
        self._warmup_needed = True
        self._invalidate_views()
        # Detach the stage `_warmup_and_create_views` attached (GPU pipeline only, matching its own
        # is_gpu guard) so the next play() can reattach cleanly. Without this, a second
        # `_warmup_and_create_views` (e.g. play() -> stop() -> play() with no reset() in between)
        # calls attach_stage() on a stage that is still attached ("Stage already attached") and
        # corrupts PhysX's native view registry (SIGSEGV inside omni.physx.tensors). Guarded by
        # get_attached_stage() so this is a no-op when close() already detached it.
        if "cuda" in self.get_device() and (physx_sim := omni.physx.get_physx_simulation_interface()):
            if physx_sim.get_attached_stage():
                physx_sim.detach_stage()

    def _on_stage_open(self, event: Any) -> None:
        from isaaclab.sim.utils.stage import get_current_stage, get_current_stage_id

        # Guard against stage open events when stage is not yet valid
        stage = get_current_stage()
        if stage is None or not stage.GetRootLayer():
            return

        try:
            new_stage_id = get_current_stage_id()
        except Exception:
            # Stage may not be ready for caching yet
            return

        if new_stage_id == self._stage_id:
            return

        self._stage_id = new_stage_id
        self._watch_prim_deletions(stage)
        self._callbacks.clear()
        self._assets_loaded = True

        def on_loading(e: Any) -> None:
            self._assets_loaded = False

        def on_loaded(e: Any) -> None:
            self._assets_loaded = True

        ctx = omni.usd.get_context()
        self._subscriptions["assets_loading"] = self._event_bus.observe_event(
            event_name=ctx.stage_event_name(omni.usd.StageEventType.ASSETS_LOADING), on_event=on_loading
        )
        self._subscriptions["assets_loaded"] = self._event_bus.observe_event(
            event_name=ctx.stage_event_name(omni.usd.StageEventType.ASSETS_LOADED), on_event=on_loaded
        )

    def _watch_prim_deletions(self, stage: Usd.Stage | None) -> None:
        """Watch only the active USD stage for removed prims."""
        if self._prim_deletion_notice is not None:
            self._prim_deletion_notice.Revoke()
            self._prim_deletion_notice = None
        if stage is not None:
            self._prim_deletion_notice = Tf.Notice.Register(
                Usd.Notice.ObjectsChanged, self._on_stage_objects_changed, stage
            )

    def _on_stage_objects_changed(self, notice: Usd.Notice.ObjectsChanged, stage: Usd.Stage) -> None:
        for path in notice.GetResyncedPaths():
            # Resyncs also report additions and layer edits where the composed prim still exists.
            if path.IsPrimPath() and not stage.GetPrimAtPath(path).IsValid():
                self._event_bus.dispatch_event(IsaacEvents.PRIM_DELETION.value, payload={"prim_path": path.pathString})
