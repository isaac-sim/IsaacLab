# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lidar sensor.

``spawn_lidar`` authors an ``OmniLidar`` prim carrying ``LidarWpm`` on OVRTX 0.7, or an
``OmniSensorLidar`` prim carrying ``lidar.generic.wpm`` on OVRTX 0.8 and newer. Those
model attributes are written explicitly because the host USD runtime does not have the
``omniSensor`` schema registered. An unregistered lidar prim type is not Xformable, so the pose
written to the renderer composes the local mount pose with the parent prim's world pose.
A renderer that implements lidar capture reads those attributes.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import warp as wp

from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from isaaclab.sensors import LidarData, SensorBase
from isaaclab.sim.utils.prims import clone, get_current_stage
from isaaclab.sim.views import FrameView
from isaaclab.utils import math as math_utils
from isaaclab.utils.warp import ProxyArray

from .ovrtx_compat import uses_ovrtx_08

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext
    from isaaclab.sim.views.base_frame_view import BaseFrameView

    from .ovrtx_lidar_cfg import OVRTXLidarCfg
    from .ovrtx_renderer import OVRTXLidarRenderData


def _apply_api_schemas(prim, names: tuple[str, ...]) -> None:
    """Record the lidar API schemas. The host runtime does not have them registered."""
    schemas = Sdf.TokenListOp()
    schemas.prependedItems = list(names)
    prim.SetMetadata("apiSchemas", schemas)


def _author_output(prim, prefix: str, cfg: OVRTXLidarCfg, ray_type: str, *, harmonized: bool) -> None:
    """Write the LidarWpm output contract."""
    coords_type = cfg.elements_coords_type.lower() if harmonized else cfg.elements_coords_type
    frame = cfg.output_frame_of_reference.lower() if harmonized else cfg.output_frame_of_reference
    prim.CreateAttribute(f"{prefix}:scanType", Sdf.ValueTypeNames.Token).Set(cfg.scan_type)
    prim.CreateAttribute(f"{prefix}:rayType", Sdf.ValueTypeNames.Token).Set(ray_type)
    prim.CreateAttribute(f"{prefix}:elementsCoordsType", Sdf.ValueTypeNames.Token).Set(coords_type)
    prim.CreateAttribute(f"{prefix}:outputFrameOfReference", Sdf.ValueTypeNames.Token).Set(frame)
    prim.CreateAttribute(f"{prefix}:instantLidar", Sdf.ValueTypeNames.Bool).Set(cfg.instant_lidar)
    prim.CreateAttribute(f"{prefix}:includeInvalidPoints", Sdf.ValueTypeNames.Bool).Set(cfg.include_invalid_points)
    prim.CreateAttribute(f"{prefix}:maxReturns", Sdf.ValueTypeNames.UInt).Set(cfg.max_returns)
    prim.CreateAttribute(f"{prefix}:farRangeM", Sdf.ValueTypeNames.Float).Set(cfg.far_range_m)
    prim.CreateAttribute(f"{prefix}:validStartAzimuthDeg", Sdf.ValueTypeNames.Float).Set(cfg.valid_start_azimuth_deg)
    prim.CreateAttribute(f"{prefix}:validEndAzimuthDeg", Sdf.ValueTypeNames.Float).Set(cfg.valid_end_azimuth_deg)
    prim.CreateAttribute(f"{prefix}:rotPatternFiringResDeg", Sdf.ValueTypeNames.Float).Set(
        cfg.rot_pattern_firing_res_deg
    )


def _sweep_group_rows(cfg: OVRTXLidarCfg) -> int:
    """Return the rays per firing group of an evenly timed solid-state sweep, or zero for any other pattern.

    Group ``k`` of an evenly timed sweep of ``n`` groups fires all its rays ``k / n`` of the scan period after the
    first group.
    """
    if cfg.scan_type != "solidState" or cfg.instant_lidar or cfg.tiled_subsampling > 1:
        return 0
    times = cfg.fire_time_ns
    rows = next((index for index, time in enumerate(times) if time != 0), len(times))
    if rows == 0 or len(times) % rows:
        return 0
    groups = len(times) // rows
    # OVRTX 0.7 accepts at most 256 firing patterns.
    if not 2 <= groups <= 256:
        return 0
    interval_ns = 1e9 * cfg.frame_rate[1] / (cfg.frame_rate[0] * groups)
    # Firing times are whole nanoseconds.
    if any(abs(time - index // rows * interval_ns) > 0.500001 for index, time in enumerate(times)):
        return 0
    return rows


def _ticks_per_group(groups: int, cfg: OVRTXLidarCfg) -> int:
    """Return the firing ticks per group of a sweep: one, or more when guard ticks must follow each group.

    When the groups do not fall evenly into the physics steps of a scan, OVRTX 0.7 can trace an approaching surface
    at the end of the physics step instead of at the firing time. Firing on twice the common grid of groups and
    physics steps avoids that. Each group fires in its first tick, and each later tick of the group is a guard that
    fires one ray, which the sensor drops.
    """
    from isaaclab.sim import SimulationContext

    sim = SimulationContext.instance()
    if sim is None:
        return 1
    steps = cfg.frame_rate[1] / (cfg.frame_rate[0] * sim.get_physics_dt())
    whole_steps = round(steps)
    if not whole_steps or not math.isclose(steps, whole_steps) or groups % whole_steps == 0:
        return 1
    ticks = 2 * math.lcm(groups, whole_steps)
    # OVRTX 0.7 accepts at most 256 firing patterns.
    return ticks // groups if ticks <= 256 else 1


def _author_patterns(prim, prefix: str, cfg: OVRTXLidarCfg, *, harmonized: bool) -> None:
    """Write the firing patterns from the configured ray arrays.

    OVRTX 0.7 fires a solid-state pattern at one time per scan. For an evenly timed sweep, write a rotary model with one
    pattern per firing tick instead. A rotary model fires one pattern per azimuth step, at evenly spaced times over the
    scan, so each pattern cancels the yaw of its step. The prim records the rays per group in the configuration and in
    the native output, which adds a ray per guard tick, so a sensor that reads an authored prim uses the same layout.
    """
    rows = 0 if harmonized else _sweep_group_rows(cfg)
    groups = len(cfg.fire_time_ns) // rows if rows else 1
    rows = rows or len(cfg.fire_time_ns)
    ticks_per_group = _ticks_per_group(groups, cfg) if groups > 1 else 1
    ticks = groups * ticks_per_group
    if ticks > 1:
        prim.SetCustomDataByKey("isaaclab:sweepGroupRows", Gf.Vec2i(rows, rows + ticks_per_group - 1))
        prim.GetAttribute(f"{prefix}:scanType").Set("rotary")
        prim.GetAttribute(f"{prefix}:validStartAzimuthDeg").Set(0.0)
        prim.GetAttribute(f"{prefix}:validEndAzimuthDeg").Set(float(ticks))
        prim.GetAttribute(f"{prefix}:rotPatternFiringResDeg").Set(1.0)
        prim.CreateAttribute(f"{prefix}:firingPatternDwellTicks", Sdf.ValueTypeNames.UInt).Set(1)
        if cfg.output_frame_of_reference == "WORLD":
            # Otherwise OVRTX places every return with the mount pose at the start of the scan.
            prim.CreateAttribute(f"{prefix}:outputMotionCompensationState", Sdf.ValueTypeNames.Bool).Set(True)
    for tick in range(ticks):
        name = f"p{tick + 1:03d}"
        if tick:
            prim.AddAppliedSchema(f"OmniSensorGenericLidarWpmFiringPatternAPI:{name}")
        pattern = f"{prefix}:firingPattern:{name}"
        group, guard = divmod(tick, ticks_per_group)
        rays = slice(group * rows, group * rows + (1 if guard else rows))
        azimuth, times = cfg.azimuth_deg[rays], cfg.fire_time_ns[rays]
        if ticks > 1:
            # The ticks span the azimuth window from its start to its end, so tick k turns k * ticks / (ticks - 1).
            yaw = tick * ticks / (ticks - 1)
            azimuth = [(angle - yaw + 180.0) % 360.0 - 180.0 for angle in azimuth]
            times = [0] * len(azimuth)
        prim.CreateAttribute(f"{pattern}:azimuthDeg", Sdf.ValueTypeNames.FloatArray).Set(Vt.FloatArray(azimuth))
        prim.CreateAttribute(f"{pattern}:elevationDeg", Sdf.ValueTypeNames.FloatArray).Set(
            Vt.FloatArray(cfg.elevation_deg[rays])
        )
        prim.CreateAttribute(f"{pattern}:fireTimeNs", Sdf.ValueTypeNames.UIntArray).Set(Vt.UIntArray(times))
        prim.CreateAttribute(f"{pattern}:channelId", Sdf.ValueTypeNames.UIntArray).Set(
            Vt.UIntArray(cfg.channel_id[rays])
        )
        prim.CreateAttribute(f"{pattern}:rangeId", Sdf.ValueTypeNames.UIntArray).Set(Vt.UIntArray())


def _author_wpm(prim, cfg: OVRTXLidarCfg, *, harmonized: bool) -> None:
    """Write ``LidarWpm`` and its firing patterns."""
    firing_pattern = "p001"
    if harmonized:
        schemas = ("OmniSensorLidarGenericWpmAPI", f"OmniSensorLidarGenericWpmFiringPatternAPI:{firing_pattern}")
        prefix = "omni:sensor:lidar:generic:wpm"
        subsampling_attr = f"{prefix}:tiledSubsampling"
        # OVRTX 0.8 treats 0 as automatic division by tile count; 1 preserves every authored slot.
        subsampling = max(1, int(cfg.tiled_subsampling))
    else:
        schemas = ("OmniSensorGenericLidarWpmAPI", f"OmniSensorGenericLidarWpmFiringPatternAPI:{firing_pattern}")
        prefix = "omni:sensor:LidarWpm"
        subsampling_attr = f"{prefix}:tiledSubSampling"
        subsampling = int(cfg.tiled_subsampling)
    _apply_api_schemas(prim, schemas)
    _author_output(prim, prefix, cfg, "idealized", harmonized=harmonized)
    prim.CreateAttribute(subsampling_attr, Sdf.ValueTypeNames.UInt).Set(subsampling)
    prim.CreateAttribute(f"{prefix}:minDetectableReflectance", Sdf.ValueTypeNames.Float).Set(0.0)
    prim.CreateAttribute(f"{prefix}:detectorNoiseVariance", Sdf.ValueTypeNames.Float).Set(0.0)
    for name in (
        "jitterAzimuthStdDevDeg",
        "jitterElevationStdDevDeg",
        "offsetAzimuthStdDevDeg",
        "offsetElevationStdDevDeg",
    ):
        prim.CreateAttribute(f"{prefix}:{name}", Sdf.ValueTypeNames.Float).Set(0.0)
    _author_patterns(prim, prefix, cfg, harmonized=harmonized)


@clone
def spawn_lidar(prim_path: str, cfg: OVRTXLidarCfg) -> Usd.Prim:
    """Spawn one lidar prim. The clone decorator replicates it across matching parents.

    The prim is authored with explicit model attributes because the host runtime does not have the
    ``omniSensor`` schema registered. A renderer that supports lidar reads those attributes.
    """
    stage = get_current_stage()
    harmonized = uses_ovrtx_08()
    prim_type = "OmniSensorLidar" if harmonized else "OmniLidar"
    prim = stage.DefinePrim(prim_path, prim_type)
    if not prim.IsValid():
        raise RuntimeError(f"Failed to create an {prim_type} prim at '{prim_path}'.")

    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*cfg.offset.pos))
    x, y, z, w = cfg.offset.rot
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
    xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))

    if harmonized:
        prim.CreateAttribute("omni:sensor:modelName", Sdf.ValueTypeNames.String).Set("lidar.generic.wpm")
        prim.CreateAttribute("omni:sensor:modelVendor", Sdf.ValueTypeNames.String).Set("nvidia")
        frame_rate_attr = "omni:sensor:frameRateHz"
    else:
        prim.CreateAttribute("omni:sensor:modelName", Sdf.ValueTypeNames.String).Set("LidarWpm")
        frame_rate_attr = "omni:sensor:frameRate"
    prim.CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("invisible")
    prim.CreateAttribute(frame_rate_attr, Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(*cfg.frame_rate))

    _author_wpm(prim, cfg, harmonized=harmonized)

    return prim


@wp.kernel
def _clear_lidar_returns_kernel(
    env_mask: wp.array(dtype=wp.bool),
    points: wp.array2d(dtype=wp.vec3f),
    intensity: wp.array2d(dtype=wp.float32),
    valid: wp.array2d(dtype=wp.bool),
):
    """Clear lidar returns for environments selected by ``env_mask``."""
    env_id, ray_id = wp.tid()
    if not env_mask[env_id]:
        return

    points[env_id, ray_id] = wp.vec3f(wp.inf, wp.inf, wp.inf)
    intensity[env_id, ray_id] = 0.0
    valid[env_id, ray_id] = False


@dataclass
class OVRTXLidarPose:
    """Parent poses and local mounts in tile order, with reusable world-pose buffers."""

    parent: BaseFrameView | tuple[torch.Tensor, torch.Tensor]
    local_pos: torch.Tensor
    local_quat: torch.Tensor
    pos_w: ProxyArray
    quat_w: ProxyArray

    @property
    def version(self) -> int | None:
        """Version of :meth:`world_poses`, or ``None`` when the parent can move at any time.

        Fallback parent poses and the local mounts are fixed for the lifetime of the lidar.
        """
        return 0 if isinstance(self.parent, tuple) else self.parent.world_pose_version

    def world_poses(self) -> tuple[ProxyArray, ProxyArray]:
        """Compose the current parent poses with the local mounts on the simulation device."""
        if isinstance(self.parent, tuple):
            parent_pos, parent_quat = self.parent
        else:
            pos, quat = self.parent.get_world_poses()
            parent_pos, parent_quat = pos.torch, quat.torch
        pos_w, quat_w = math_utils.combine_frame_transforms(parent_pos, parent_quat, self.local_pos, self.local_quat)
        self.pos_w.torch.copy_(pos_w)
        self.quat_w.torch.copy_(quat_w)
        return self.pos_w, self.quat_w


class OVRTXLidar(SensorBase):
    """Lidar sensor captured by one renderer.

    Each environment contributes one LidarWpm prim.
    ``scan_type`` selects a solid-state or rotary scan. A capture submits those prims as
    tiles of one lidar render product, in environment order, and writes the split point cloud into
    :attr:`data`. The buffer length is the full scan: one firing of the pattern for a solid-state
    scan, or one firing at every azimuth step for a rotary scan. OVRTX scans only while simulated
    time advances, so the scan has no returns before the first physics step, and after a reset until
    a step of simulated time completes a new scan.
    """

    cfg: OVRTXLidarCfg

    def __init__(self, cfg: OVRTXLidarCfg, sim: SimulationContext):
        """Spawn the lidar prims and register the shared renderer.

        Args:
            cfg: Lidar configuration. ``renderer_cfg`` selects the renderer that captures the scan.
            sim: The simulation the sensor belongs to.
        """
        super().__init__(cfg, sim)

        self._data: LidarData | None = None
        self._render_data = None
        self._force_capture = False

        from isaaclab import sim as sim_utils

        spawn = self.cfg.spawn
        if spawn is None:
            if not sim_utils.find_matching_prims(self.cfg.prim_path):
                raise RuntimeError(f"Lidar spawn is None, but no lidar prim was found at {self.cfg.prim_path!r}.")
        else:
            spawn_target = spawn.spawn_path or self.cfg.prim_path
            if sim_utils.find_first_matching_prim(spawn_target) is None:
                spawn.func(spawn_target, self.cfg)

            if not sim_utils.find_matching_prims(spawn_target):
                raise RuntimeError(f"Could not find a lidar prim at {spawn_target!r}.")

        self._sim.require_visual_shapes()
        self._renderer = self._sim.get_or_create_backend(self.cfg.renderer_cfg)
        prim = sim_utils.find_first_matching_prim(self.cfg.prim_path)
        self._sweep_group_rows = prim.GetCustomDataByKey("isaaclab:sweepGroupRows") if prim else None
        if self._sweep_group_rows is not None:
            self._renderer.require_sweep_motion()

    def __del__(self, _sys=sys):
        """Release the render product. Skipped while the interpreter is shutting down."""
        if _sys.is_finalizing() or _sys.meta_path is None:
            return

        renderer = getattr(self, "_renderer", None)
        if renderer is not None:
            renderer.cleanup_lidar(getattr(self, "_render_data", None))

    @property
    def data(self) -> LidarData:
        """Latest lidar returns. Reading this captures the sensor when its buffers are due."""
        self._update_outdated_buffers()
        return self._data

    def update(self, dt: float, force_recompute: bool = False):
        """Advance the sensor clock.

        Args:
            dt: Time elapsed since the previous sensor update, in seconds.
            force_recompute: When True, publish the newest scan even if the sampling period has not expired.
        """
        self._force_capture = force_recompute
        try:
            if self._is_initialized and force_recompute:
                # Another sensor may have kept a newer scan since this lidar last published.
                self._data_dirty = True
            super().update(dt, force_recompute=force_recompute)
        finally:
            self._force_capture = False

    @property
    def supports_batch_update(self) -> bool:
        """Group lidars with other batched sensors during eager scene updates."""
        return True

    def reset(self, env_ids=None, env_mask=None) -> None:
        """Clear returns for the reset environments until a scan from after the reset completes.

        A global lidar has one buffer row. Scene environment IDs and masks therefore
        clear the whole scan instead of indexing that row as if it were a replicated tile.
        """
        # World lidars have no per-environment rows; any scene reset refreshes the whole lidar.
        if self._is_global:
            env_ids = env_mask = None

        reset_mask = self._resolve_indices_and_mask(env_ids, env_mask)
        super().reset(env_mask=reset_mask)

        if self._data is None:
            return

        # Clear the kept scan too, so a read before the next timed step cannot restore the old returns.
        for data in (self._data, self._render_data.scan if self._render_data is not None else None):
            if data is None:
                continue
            wp.launch(
                _clear_lidar_returns_kernel,
                dim=(self._num_envs, data.points.warp.shape[1]),
                inputs=[reset_mask, data.points.warp, data.intensity.warp, data.valid.warp],
                device=self._device,
            )
        # An instant scan fires every ray at the end of its step, so the first scan after the reset is already clean.
        if self._render_data is not None and not self.cfg.instant_lidar:
            self._renderer.reset_lidar(self._render_data, reset_mask)

    def _initialize_impl(self):
        """Allocate the return buffers and register the tiled lidar product."""
        super()._initialize_impl()

        from isaaclab import sim as sim_utils

        num_rays = self.cfg.num_rays()
        self._data = LidarData(self._num_envs, num_rays, self._device)
        provider = self._sim.get_scene_data_provider()
        self._sim.render_context.ensure_prepare_stage(self.stage, provider.num_envs)
        lidar_paths = [str(prim.GetPath()) for prim in sim_utils.find_matching_prims(self.cfg.prim_path, self.stage)]
        if not lidar_paths:
            raise RuntimeError(f"Lidar prim '{self.cfg.prim_path}' was not found after the scene was cloned.")

        render_data = self._renderer.create_lidar_render_data(
            self.cfg, lidar_paths, self._num_envs, sweep_group_rows=self._sweep_group_rows
        )
        try:
            render_data.pose = self._bind_pose(render_data, lidar_paths)
        except Exception:
            self._renderer.cleanup_lidar(render_data)
            raise
        self._render_data = render_data

    def _invalidate_initialize_callback(self, event):
        """Release the lidar product so the next initialization does not leave the previous one.

        A hard reset runs initialization again on this sensor. ``__del__`` is too late: replacing
        ``_render_data`` would leave the previous product and its output buffers registered.
        """
        if self._render_data is not None:
            self._renderer.cleanup_lidar(self._render_data)
        self._render_data = None
        super()._invalidate_initialize_callback(event)

    def _update_buffers_impl(self, env_mask: wp.array):
        """Publish the newest scan when any environment is due, and write only the due environments.

        A tiled product cannot render one tile. A forced capture still publishes when the sampling
        period has not expired. ``update`` marks the buffers dirty without filling ``_is_outdated``,
        so a forced capture, like ``update_period == 0``, writes every environment.

        The read steps the engine through :meth:`~isaaclab_ov.renderers.OVRTXRenderer.render_batch`, as a camera read
        does, when simulated time advanced since the engine's last step. Each timed step keeps every lidar's newest scan
        in its render data, so a camera or another lidar may have taken the step first.
        """
        due_envs_only = self.cfg.update_period > 0.0 and not self._force_capture
        if due_envs_only and not bool(env_mask.numpy().any()):
            return

        self._sim.render_context.update_scene_state(self._sim.get_physics_step_count())
        self._renderer.render_batch((self._render_data.render_product_path,))
        self._render_data.copy_scan(self._data, env_mask if due_envs_only else self._ALL_ENV_MASK)

    def _read_authored_mounts(self, authored_paths: list[str], tile_paths: list[str]) -> tuple[list, list]:
        """Read local USD transforms once and order them like the tiled render product."""
        mounts = {}
        for path in authored_paths:
            # OmniLidar may be unregistered in host USD. XformCache then skips its authored xform ops.
            transform = Gf.Transform(UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).GetLocalTransformation())
            rotation = transform.GetRotation().GetQuat()
            mounts[Sdf.Path(path)] = (tuple(transform.GetTranslation()), (*rotation.imaginary, rotation.real))

        if len(mounts) == 1:
            pos, rot = next(iter(mounts.values()))
            return [pos], [rot]

        # Native copies can exist only in OvRTX. Resolve each missing tile against its source subtree.
        sources = {
            Sdf.Path(target): Sdf.Path(root)
            for root, targets in self._renderer.scene.clone_copies
            for target in targets
        }
        positions, rotations = [], []
        for tile_path in tile_paths:
            path = Sdf.Path(tile_path)
            if path not in mounts:
                for prefix in reversed(path.GetPrefixes()):
                    if prefix in sources:
                        path = path.ReplacePrefix(prefix, sources[prefix])
                        break
            if path not in mounts:
                raise RuntimeError(f"Cannot resolve the authored lidar mount for {tile_path!r}.")
            pos, rot = mounts[path]
            positions.append(pos)
            rotations.append(rot)
        return positions, rotations

    def _bind_pose(self, render_data: OVRTXLidarRenderData, authored_paths: list[str]) -> OVRTXLidarPose:
        """Bind the mount and parent poses for the lifetime of the tiled product."""
        from isaaclab import sim as sim_utils

        if self.cfg.spawn is None:
            positions, rotations = self._read_authored_mounts(authored_paths, render_data.lidar_paths)
        else:
            positions, rotations = self.cfg.offset.pos, self.cfg.offset.rot

        parent_expr = "/".join(sim_utils.split_path_expr(self.cfg.prim_path)[:-1])
        parents = list(sim_utils.find_matching_prims(parent_expr, self.stage)) if parent_expr else []
        if parents and all(prim.IsA(UsdGeom.Xformable) for prim in parents):
            parent = FrameView(parent_expr, device=self._device, stage=self.stage)
            render_data.resources.callback(parent.close)
            if parent.count != self._num_envs:
                raise RuntimeError(
                    f"Lidar '{self.cfg.prim_path}' has {self._num_envs} instances, but parent"
                    f" '{parent_expr}' resolved {parent.count} poses."
                )
        else:
            parent = self._fallback_parent_poses()

        return OVRTXLidarPose(
            parent=parent,
            local_pos=torch.tensor(positions, dtype=torch.float32, device=self._device).expand(self._num_envs, -1),
            local_quat=torch.tensor(rotations, dtype=torch.float32, device=self._device).expand(self._num_envs, -1),
            pos_w=ProxyArray(wp.empty(self._num_envs, dtype=wp.vec3f, device=self._device)),
            quat_w=ProxyArray(wp.empty(self._num_envs, dtype=wp.quatf, device=self._device)),
        )

    def _fallback_parent_poses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Use clone-plan origins for tiled lidars and the stage origin for a global lidar."""
        if self._is_global:
            origins = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
        else:
            plan = self._sim.get_clone_plan()
            if plan is None or plan.positions is None:
                origins = torch.zeros((self._num_envs, 3), dtype=torch.float32, device=self._device)
            else:
                origins = torch.as_tensor(plan.positions, dtype=torch.float32, device=self._device)
                if origins.shape != (self._num_envs, 3):
                    raise RuntimeError(
                        f"Lidar '{self.cfg.prim_path}' has {self._num_envs} instances, but the clone plan has"
                        f" origins of shape {tuple(origins.shape)}."
                    )

        quat = torch.zeros((self._num_envs, 4), dtype=torch.float32, device=self._device)
        quat[:, 3] = 1.0
        return origins, quat
