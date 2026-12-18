# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct RL environment for hydroelastic tactile nut threading."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import gymnasium as gym
import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sensors import TactileSensor
from newton import ModelFlags
from newton.solvers import SolverMuJoCo

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_angle_axis,
    quat_from_euler_xyz,
    quat_mul,
)

from .geometry import (
    advance_screw_turns,
    bolt_prim_name,
    get_metric_spec,
    grip_tanh_gate,
    nut_engaged_on_bolt,
    nut_prim_name,
)
from .nut_threading_env_cfg import (
    ACTIVE_JOINT_NAMES,
    CURLED_FINGERS_RAD,
    MAP_SIZE,
    PAD_SOLIMP,
    SHARPA_PAD_PRIORITY,
    SHARPA_PAD_SOLREF,
    TABLE_POS_E,
    TABLE_SIZE_M,
    NutThreadingEnvCfg,
    make_tactile_sensor_cfgs,
    parked_bolt_pos,
    parked_nut_pos,
)
from .pinch_ik import (
    FINGERTIP_PAD_CONTACT_POINTS_M,
    get_rizon_sharpa_asset_dir,
    load_taxel_layouts,
    pooled_pad_cell_geometry,
    solve_pinch_on_bolt_pose,
)

_PATCH_WEIGHT_FLOOR: float = 1.0e-9

# Piecewise-linear Sharpa tactile encoding: 100/255 levels on [0, 0.5 mm] at 5 um/level,
# then 30 um/level up to 5.15 mm (matching hardware quantization and light-touch sensitivity).
SHARPA_GRAY_BREAKPOINT: int = 100
SHARPA_GRAY_MAX: int = 255
SHARPA_BREAKPOINT_M: float = 0.0005
SHARPA_LOW_RANGE_M_PER_GRAY: float = 0.000005
SHARPA_HIGH_RANGE_M_PER_GRAY: float = 0.00003
SHARPA_SENSOR_MAX_M: float = SHARPA_BREAKPOINT_M + SHARPA_HIGH_RANGE_M_PER_GRAY * (
    SHARPA_GRAY_MAX - SHARPA_GRAY_BREAKPOINT
)
_SHARPA_GRAY_TOLERANCE: float = 1.0e-3
_RESET_FINGERTIP_IK_ITERS: int = 20
_RESET_FINGERTIP_IK_TOLERANCE_M: float = 0.001


def sharpa_levels_from_depth(depth_m: torch.Tensor) -> torch.Tensor:
    """Encode physical pad indentation [m] to Sharpa sensor grey levels in ``[0, 1]``."""
    gray = torch.where(
        depth_m < SHARPA_BREAKPOINT_M,
        depth_m / SHARPA_LOW_RANGE_M_PER_GRAY,
        (depth_m - SHARPA_BREAKPOINT_M) / SHARPA_HIGH_RANGE_M_PER_GRAY + SHARPA_GRAY_BREAKPOINT,
    )
    return (gray + _SHARPA_GRAY_TOLERANCE).clamp(0.0, SHARPA_GRAY_MAX).floor() / SHARPA_GRAY_MAX


def depth_from_sharpa_levels(levels: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`sharpa_levels_from_depth`, returning physical indentation [m]."""
    gray = torch.round(levels * SHARPA_GRAY_MAX)
    return torch.where(
        gray < SHARPA_GRAY_BREAKPOINT,
        gray * SHARPA_LOW_RANGE_M_PER_GRAY,
        SHARPA_BREAKPOINT_M + SHARPA_HIGH_RANGE_M_PER_GRAY * (gray - SHARPA_GRAY_BREAKPOINT),
    )


def _unscale(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    return (2.0 * x - upper - lower) / (upper - lower).clamp(min=1.0e-6)


def _skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    """Batched skew-symmetric cross-product matrices ``[v]_x`` for ``v`` of shape ``(N, 3)``."""
    z, (vx, vy, vz) = torch.zeros_like(v[:, 0]), (v[:, 0], v[:, 1], v[:, 2])
    return torch.stack(
        (torch.stack((z, -vz, vy), -1), torch.stack((vz, z, -vx), -1), torch.stack((-vy, vx, z), -1)), dim=-2
    )


def _sample_in_ball(shape: tuple[int, ...], radius: float, device: torch.device) -> torch.Tensor:
    """Sample uniformly inside a 3D Euclidean ball of radius ``radius``."""
    v = torch.randn((*shape, 3), dtype=torch.float32, device=device)
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1.0e-8)
    r = torch.rand((*shape, 1), dtype=torch.float32, device=device).pow(1.0 / 3.0) * float(radius)
    return v * (r / norm)


@wp.kernel(enable_backward=False)
def _raycast_penetration_pool_kernel(
    pad_pos_w: wp.array2d(dtype=wp.vec3),
    pad_quat_w: wp.array2d(dtype=wp.quat),
    taxel_points: wp.array2d(dtype=wp.vec3),
    taxel_inward: wp.array2d(dtype=wp.vec3),
    taxel_cell: wp.array2d(dtype=wp.int32),
    active_nut_shape: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    shape_body: wp.array(dtype=wp.int32),
    shape_transform: wp.array(dtype=wp.transform),
    shape_scale: wp.array(dtype=wp.vec3),
    shape_source_ptr: wp.array(dtype=wp.uint64),
    max_depth_m: float,
    out_pooled_depth: wp.array3d(dtype=wp.float32),
) -> None:
    """Raycast taxels along inward pad normals into each env's active nut mesh and max-pool to ``(N, 2, H*W)``."""
    env, pad, tid = wp.tid()
    cell = taxel_cell[pad, tid]
    shape = active_nut_shape[env]
    if cell < 0 or shape < 0:
        return
    pad_to_world = wp.transform(pad_pos_w[env, pad], pad_quat_w[env, pad])
    origin = wp.transform_point(pad_to_world, taxel_points[pad, tid])
    direction = wp.transform_vector(pad_to_world, taxel_inward[pad, tid])

    shape_to_world = shape_transform[shape]
    body = shape_body[shape]
    if body >= 0:
        shape_to_world = wp.transform_multiply(body_q[body], shape_to_world)
    world_to_shape = wp.transform_inverse(shape_to_world)
    origin_local = wp.transform_point(world_to_shape, origin)
    direction_local = wp.transform_vector(world_to_shape, direction)
    scale = shape_scale[shape]
    if scale[0] != 1.0 or scale[1] != 1.0 or scale[2] != 1.0:
        inv_scale = wp.vec3(
            1.0 / scale[0] if scale[0] != 0.0 else 0.0,
            1.0 / scale[1] if scale[1] != 0.0 else 0.0,
            1.0 / scale[2] if scale[2] != 0.0 else 0.0,
        )
        origin_local = wp.cw_mul(origin_local, inv_scale)
        direction_local = wp.cw_mul(direction_local, inv_scale)
    query = wp.mesh_query_ray(shape_source_ptr[shape], origin_local, direction_local, max_depth_m, -1)
    if query.result and query.sign < 0.0 and query.t >= 0.0 and query.t < max_depth_m:
        wp.atomic_max(out_pooled_depth, env, pad, cell, query.t)


def compute_patch_features(
    levels: torch.Tensor,
    points_local: torch.Tensor,
    *,
    cell_area_m2: float,
    full_scale_m: float,
    pad_stiffness_pa_m: float,
) -> torch.Tensor:
    """Reduce normalized tactile maps ``(N, H, W)`` with flattened pad-local cell points ``(H*W, 3)`` [m] to ``(N, 7)``.

    Output columns are ``[force_N, cop_xyz_pad_m (3), contact_frac, peak_norm, spread_pad_m]``.
    """
    depth = levels.reshape(levels.shape[0], -1) * full_scale_m
    total_depth = depth.sum(dim=-1)
    force = pad_stiffness_pa_m * total_depth * cell_area_m2
    fraction = (depth > 0.0).float().mean(dim=-1)
    peak = depth.amax(dim=-1) / full_scale_m

    contact = (total_depth > 0.0).unsqueeze(-1)
    weight = total_depth.unsqueeze(-1).clamp(min=_PATCH_WEIGHT_FLOOR)
    cop = torch.where(contact, (depth.unsqueeze(-1) * points_local.unsqueeze(0)).sum(dim=-2) / weight, 0.0)
    variance = (depth * (points_local.unsqueeze(0) - cop.unsqueeze(-2)).square().sum(dim=-1)).sum(
        dim=-1, keepdim=True
    ) / weight
    spread = torch.where(contact, variance.clamp(min=0.0).sqrt(), 0.0)
    return torch.cat((force.unsqueeze(-1), cop, fraction.unsqueeze(-1), peak.unsqueeze(-1), spread), dim=-1)


class NutThreadingEnv(DirectRLEnv):
    """Hydroelastic tactile nut threading on Flexiv Rizon 4s + Sharpa Wave with Newton hydroelastic pads."""

    cfg: NutThreadingEnvCfg

    def __init__(self, cfg: NutThreadingEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        cfg.sync_derived_fields()
        self._specs = tuple(get_metric_spec(s) for s in cfg.nut_sizes)
        self._num_nuts = len(self._specs)

        self._base_q_active_np: np.ndarray | None = solve_pinch_on_bolt_pose(
            bolt_base_xyz=cfg.bolt_base_pos_e,
            nut_specs=self._specs,
            pinch_clearance_m=cfg.reset_pinch_clearance_m,
            start_depth_m=cfg.reset_ik_seed_depth_m,
            bolt_pos_noise_m=cfg.bolt_pos_noise_m,
        )

        pads_dir = get_rizon_sharpa_asset_dir() / "pads"

        def _load_pad_mesh(stem: str) -> newton.Mesh:
            with np.load(pads_dir / f"{stem}_mesh.npz") as data:
                return newton.Mesh(
                    data["vertices"],
                    data["faces"].ravel(),
                    compute_inertia=False,
                    sdf=newton.SDF.create_from_file(pads_dir / f"{stem}.newton_sdf.npz"),
                )

        self._thumb_pad_mesh, self._index_pad_mesh = _load_pad_mesh("thumb"), _load_pad_mesh("4f")
        try:
            super().__init__(cfg, render_mode, **kwargs)
        finally:
            # Release startup CPU pad meshes + SDFs once Newton has finalized its cloned model.
            self._thumb_pad_mesh = None
            self._index_pad_mesh = None

        self.robot: Articulation = self.scene["robot"]
        self.nuts: list[RigidObject] = [self.scene[f"nut_{s.name.lower()}"] for s in self._specs]
        self.bolts: list[RigidObject] = [self.scene[f"bolt_{s.name.lower()}"] for s in self._specs]
        self.tactile_thumb: TactileSensor | None = self.scene.sensors.get("tactile_thumb")
        self.tactile_index: TactileSensor | None = self.scene.sensors.get("tactile_index")
        self._init_task_buffers()

    # Scene setup & pre-baked hydroelastic pad attachment

    def _make_world_builder_hook(self) -> Callable[[newton.ModelBuilder, int, np.ndarray, np.ndarray], None]:
        thumb_mesh, index_mesh = self._thumb_pad_mesh, self._index_pad_mesh
        pad_kh, pad_mu, pad_gap = float(self.cfg.pad_kh), float(self.cfg.pad_mu), float(self.cfg.pad_contact_gap)
        use_hydro = bool(self.cfg.hydroelastic_contact)

        def _configure_world(
            builder: newton.ModelBuilder, world_idx: int, env_position: np.ndarray, env_rotation: np.ndarray
        ) -> None:
            del env_position, env_rotation
            world = builder.current_world
            pad_cfg = newton.ModelBuilder.ShapeConfig(
                is_hydroelastic=use_hydro, kh=pad_kh, margin=0.0, gap=pad_gap, density=0.0, is_visible=False, mu=pad_mu
            )

            def _filter_self(shapes: Sequence[int]) -> None:
                for i_idx, s_a in enumerate(shapes):
                    for s_b in shapes[i_idx + 1 :]:
                        builder.add_shape_collision_filter_pair(s_a, s_b)

            def _filter_cross(group_a: Sequence[int], group_b: Sequence[int]) -> None:
                for s_a in group_a:
                    for s_b in group_b:
                        builder.add_shape_collision_filter_pair(s_a, s_b)

            # Filter only duplicate USD elastomers, intra-finger pairs, nested palm/thumb-MC hulls,
            # hydro-vs-hydro pad pair, cross-size parked fastener pairs, and bolt-table / ground pairs.
            finger_shapes: dict[str, list[int]] = {f: [] for f in ("thumb", "index", "middle", "ring", "pinky")}
            body_shapes: dict[str, list[int]] = {}
            nut_shapes: list[tuple[str, int]] = []
            bolt_shapes: list[tuple[str, int]] = []
            table_shapes: list[int] = []
            ground_shapes: list[int] = []
            for s_idx, label in enumerate(builder.shape_label):
                lbl = str(label)
                if "GroundPlane" in lbl or "CollisionPlane" in lbl:
                    ground_shapes.append(s_idx)
                elif builder.shape_world[s_idx] != world:
                    continue
                elif "/Nut_" in lbl:
                    nut_shapes.append((lbl.split("/Nut_", 1)[1].split("/", 1)[0], s_idx))
                elif "/Bolt_" in lbl:
                    bolt_shapes.append((lbl.split("/Bolt_", 1)[1].split("/", 1)[0], s_idx))
                elif "/Table/" in lbl:
                    table_shapes.append(s_idx)
                elif "/Robot/" in lbl:
                    if "elastomer_HB1" in lbl and ("right_thumb_elastomer" in lbl or "right_index_elastomer" in lbl):
                        builder.shape_flags[s_idx] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
                        continue
                    body_idx = builder.shape_body[s_idx]
                    if body_idx >= 0:
                        body_name = str(builder.body_label[body_idx]).rsplit("/", 1)[-1]
                        body_shapes.setdefault(body_name, []).append(s_idx)
                        side, _, rest = body_name.partition("_")
                        finger = rest.split("_", 1)[0]
                        if side in ("left", "right") and finger in finger_shapes:
                            finger_shapes[finger].append(s_idx)

            bolt_ids, nut_ids = [s for _, s in bolt_shapes], [s for _, s in nut_shapes]
            _filter_self(bolt_ids)
            _filter_self(nut_ids)
            _filter_cross(bolt_ids, table_shapes)
            _filter_cross(bolt_ids, ground_shapes)
            _filter_cross(nut_ids, ground_shapes)
            for b_size, b_shape in bolt_shapes:
                for n_size, n_shape in nut_shapes:
                    if n_size != b_size:
                        builder.add_shape_collision_filter_pair(b_shape, n_shape)

            pad_shapes: list[int] = []
            for finger, body_suffix, mesh in (
                ("thumb", "right_thumb_elastomer", thumb_mesh),
                ("index", "right_index_elastomer", index_mesh),
            ):
                (pad_body,) = [
                    i
                    for i, lbl in enumerate(builder.body_label)
                    if builder.body_world[i] == world and str(lbl).endswith(body_suffix)
                ]
                pad_shape = builder.add_shape_mesh(
                    body=pad_body,
                    mesh=mesh,
                    cfg=pad_cfg,
                    label=f"/World/envs/env_{world_idx}/Robot/{body_suffix}/{finger}_pad",
                )
                finger_shapes[finger].append(pad_shape)
                pad_shapes.append(pad_shape)

            for shapes in finger_shapes.values():
                _filter_self(shapes)
            _filter_cross(body_shapes.get("right_hand_C_MC", ()), body_shapes.get("right_thumb_MC", ()))
            _filter_self(pad_shapes)
            _filter_cross(pad_shapes, ground_shapes)

            for attr_name, raw_val, use_dtype in (
                ("mujoco:solref", SHARPA_PAD_SOLREF, True),
                ("mujoco:solref_mode", 1, False),
                ("mujoco:geom_solimp", PAD_SOLIMP, True),
                ("mujoco:geom_priority", SHARPA_PAD_PRIORITY, False),
            ):
                attr = builder.custom_attributes.get(attr_name)
                if attr is not None:
                    attr.values = attr.values or {}
                    val = attr.dtype(*raw_val) if use_dtype else raw_val
                    for pad_shape in pad_shapes:
                        attr.values[pad_shape] = val

        return _configure_world

    def _init_sim(self, render_mode: str | None = None, **kwargs) -> None:
        # Resolve the public robot USD lazily at startup so config import needs no asset cache or network.
        if not self.cfg.scene.robot.spawn.usd_path:
            self.cfg.scene.robot.spawn.usd_path = str(
                get_rizon_sharpa_asset_dir() / "usd_structured" / "rizon4s_sharpa_wave.usda"
            )

        # Size Newton's CollisionPipeline contact & triangle-pair budgets against the final runtime num_envs.
        physics_cfg = self.cfg.sim.physics
        if isinstance(physics_cfg, NewtonCfg) and physics_cfg.collision_cfg is not None:
            coll_cfg = physics_cfg.collision_cfg
            n_envs = max(1, int(self.cfg.scene.num_envs))
            if coll_cfg.rigid_contact_max is None:
                solver_cfg = physics_cfg.solver_cfg
                nconmax = max(
                    600,
                    int(solver_cfg.nconmax) if isinstance(solver_cfg, MJWarpSolverCfg) and solver_cfg.nconmax else 600,
                )
                coll_cfg.rigid_contact_max = max(4 * nconmax * n_envs, 65_536)
            if coll_cfg.max_triangle_pairs is None:
                coll_cfg.max_triangle_pairs = min(max(1_000_000, 24_576 * n_envs), 1 << 26)

        # Attach dense taxel TactileSensorCfgs onto cfg.scene only during declarative scene creation
        # so InteractiveScene builds them natively while params/env.yaml stays OmegaConf-lightweight.
        transient_sensors: list[str] = []
        if self.cfg.enable_tactile_obs and self.cfg.hydroelastic_contact:
            thumb_cfg, index_cfg = make_tactile_sensor_cfgs(
                reference_search_m=self.cfg.tactile_reference_search_m, pool_size=self.cfg.tactile_pool_size
            )
            for name, sensor_cfg in (("tactile_thumb", thumb_cfg), ("tactile_index", index_cfg)):
                if not hasattr(self.cfg.scene, name):
                    setattr(self.cfg.scene, name, sensor_cfg)
                    transient_sensors.append(name)
        try:
            with newton_builder_world_hook(self._make_world_builder_hook()):
                super()._init_sim(render_mode, **kwargs)
        finally:
            for name in transient_sensors:
                if hasattr(self.cfg.scene, name):
                    delattr(self.cfg.scene, name)

    def _configure_gym_env_spaces(self) -> None:
        super()._configure_gym_env_spaces()
        if self.cfg.enable_tactile_obs:
            stack = max(1, int(self.cfg.obs_stack))
            map_hw = MAP_SIZE // self.cfg.tactile_pool_size
            self.single_observation_space["tactile"] = gym.spaces.Box(
                low=0.0, high=1.0, shape=(2 * stack, map_hw, map_hw), dtype=np.float32
            )

    # Task tensors & static geometry lookup tables

    def _init_task_buffers(self) -> None:
        n, k, dev = self.num_envs, self._num_nuts, self.device

        def _t(vals, dtype=torch.float32) -> torch.Tensor:
            return torch.tensor(vals, dtype=dtype, device=dev)

        def _z(*shape: int, dtype=torch.float32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=dev)

        def _eye_quat(*lead: int) -> torch.Tensor:
            q = _z(*lead, 4)
            q[..., 3] = 1.0
            return q

        name_to_jidx = {name: i for i, name in enumerate(self.robot.joint_names)}
        self._active_joint_ids = _t([name_to_jidx[nm] for nm in ACTIVE_JOINT_NAMES], torch.long)
        self._curled_joint_ids = _t([name_to_jidx[nm] for nm in CURLED_FINGERS_RAD if nm in name_to_jidx], torch.long)
        self._curled_joint_vals = _t([val for nm, val in CURLED_FINGERS_RAD.items() if nm in name_to_jidx])

        body_to_idx = {name: i for i, name in enumerate(self.robot.body_names)}
        self._palm_body_idx = body_to_idx["right_hand_C_MC"]
        self._thumb_body_idx = body_to_idx["right_thumb_elastomer"]
        self._index_body_idx = body_to_idx["right_index_elastomer"]

        limits, act_ids = self.robot.data.joint_pos_limits.torch[0], self._active_joint_ids
        self._joint_lo, self._joint_hi = limits[:, 0].clone(), limits[:, 1].clone()
        self._active_lo, self._active_hi = self._joint_lo[act_ids], self._joint_hi[act_ids]
        self._active_vel_lim = self.robot.data.joint_vel_limits.torch[0, act_ids].clamp(min=1.0e-3).clone()

        # Nominal IK base pose, live 2-finger pinch IK indices, and per-group slew budget.
        self._base_q_active = _t(self._base_q_active_np)
        self._base_q_active_np = None
        self._thumb_local_pt = _t(FINGERTIP_PAD_CONTACT_POINTS_M["thumb"])
        self._index_local_pt = _t(FINGERTIP_PAD_CONTACT_POINTS_M["index"])
        self._pinch_pad_body_ids = _t([self._thumb_body_idx, self._index_body_idx], torch.long)
        jac_off = int(self.robot.is_fixed_base)
        self._pinch_jacobi_body_ids = (self._thumb_body_idx - jac_off, self._index_body_idx - jac_off)
        self._pinch_ik_jac_cols = act_ids + int(self.robot.num_base_dofs)
        self._pinch_pad_offsets = torch.stack((self._thumb_local_pt, self._index_local_pt), dim=0)
        self._pinch_ik_eye = torch.eye(6, dtype=torch.float32, device=dev).unsqueeze(0)
        slew = [self.cfg.arm_joint_slew_rate_rad_s] * 7 + [self.cfg.joint_slew_rate_rad_s] * 9
        self._step_delta = _t(slew) * self.step_dt

        # Per-size metric thread lookup tables on GPU.
        self._major_diam_m = _t([s.major_diameter_m for s in self._specs])
        self._pitch_m = _t([s.pitch_m for s in self._specs])
        self._across_flats_m = _t([s.across_flats_m for s in self._specs])
        self._outer_radius_m = _t([s.outer_radius_m for s in self._specs])
        self._nut_height_m = _t([s.nut_height_m for s in self._specs])
        self._bolt_height_m = _t([s.bolt_height_m for s in self._specs])
        self._flange_height_m = _t([s.flange_height_m for s in self._specs])
        self._nut_symmetry = _t([float(s.symmetry_order) for s in self._specs])

        style_order = ("hex", "square", "wing")
        self._style_onehot = _z(k, 3)
        for idx, spec in enumerate(self._specs):
            self._style_onehot[idx, style_order.index(spec.style)] = 1.0
        self._hex_indices = _t([i for i, s in enumerate(self._specs) if s.style == "hex"], torch.long)
        self._non_hex_indices = _t([i for i, s in enumerate(self._specs) if s.style != "hex"], torch.long)

        # Blind-reset Z bounds & mean bolt tip height across configured nut variants.
        g_flange, g_bolt, g_nut = self._flange_height_m, self._bolt_height_m, self._nut_height_m
        self._mean_bolt_tip_offset = float((g_flange + g_bolt).mean().item())
        self._mean_tip_nut_z_offset = float((g_flange + g_bolt + 0.5 * g_nut).mean().item())
        self._blind_z_min_offset = float((g_flange + 0.5 * g_nut).max().item())
        self._blind_z_max_offset = float((g_flange + g_bolt + 0.5 * g_nut).max().item())
        self._max_outer_radius_m = float(self._outer_radius_m.max().item())

        if self.cfg.hydroelastic_contact:
            c = self.sim.backend_manager.backend.contacts
            if c is None or not c.per_contact_shape_properties or c.rigid_contact_stiffness is None:
                raise RuntimeError("Hydroelastic contact requires Newton per-contact stiffness buffers.")

        if self.cfg.enable_tactile_obs:
            layouts = load_taxel_layouts()
            th_cells, self._thumb_cell_area_m2 = pooled_pad_cell_geometry(layouts, "thumb", self.cfg.tactile_pool_size)
            ix_cells, self._index_cell_area_m2 = pooled_pad_cell_geometry(layouts, "finger", self.cfg.tactile_pool_size)
            self._thumb_cell_pts, self._index_cell_pts = _t(th_cells), _t(ix_cells)
            if not self.cfg.hydroelastic_contact:
                self._init_raycast_tactile(layouts)

        # Runtime episode state, DR buffers & action filters.
        self._env_arange = torch.arange(n, dtype=torch.long, device=dev)
        self._nut_slots = torch.arange(k, dtype=torch.long, device=dev)
        self._z_axis = _t((0.0, 0.0, 1.0))
        self._parked_bolt_pos = _t([parked_bolt_pos(i) for i in range(k)])
        self._parked_nut_pos = _t([parked_nut_pos(i) for i in range(k)])
        self.active_nut_idx = _z(n, dtype=torch.long)
        self._prev_active_nut_idx = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._parked_initialized, self._last_nonfinite = _z(n, dtype=torch.bool), _z(n, dtype=torch.bool)
        self.bolt_pos, self.bolt_tip_pos = _z(n, k, 3), _z(n, k, 3)
        self.bolt_pos_bias, self.coarse_vision_bias, self.reset_tilt_rad = _z(n, 3), _z(n, 3), _z(n)

        self.env_grip_friction = torch.full((n,), float(self.cfg.pad_mu), dtype=torch.float32, device=dev)
        self.env_bolt_friction = torch.full((n,), 0.4, dtype=torch.float32, device=dev)
        self.env_screw_torque_nm = _z(n)
        self._nut_spin_dofs: torch.Tensor | None = None
        self._dof_frictionloss: torch.Tensor | None = None
        self._init_domain_randomization()

        self.nut_pos, self.nut_lin_vel, self.nut_ang_vel = _z(n, k, 3), _z(n, k, 3), _z(n, k, 3)
        self.nut_rot = _eye_quat(n, k)
        self.nut_prev_rot = self.nut_rot.clone()
        self.nut_engaged, self.nut_prev_engaged = _z(n, k, dtype=torch.bool), _z(n, k, dtype=torch.bool)
        self.nut_screwed = _z(n, k, dtype=torch.bool)
        self.nut_axial_depth_m, self.nut_radial_dist_m = _z(n, k), _z(n, k)
        self.nut_depth_baseline_m = torch.full((n, k), -1.0, dtype=torch.float32, device=dev)
        self.nut_yaw_turns, self.nut_screw_turns = _z(n, k), _z(n, k)
        self.nut_screw_turns_best, self.nut_screw_turns_gain = _z(n, k), _z(n, k)

        self.palm_pos, self.thumb_pad_pos, self.index_pad_pos, self.pinch_centre_pos = (_z(n, 3) for _ in range(4))
        self.palm_rot, self.thumb_pad_rot, self.index_pad_rot = (_eye_quat(n) for _ in range(3))
        self.thumb_nut_dist, self.index_nut_dist = _z(n), _z(n)
        self.screw_gate = torch.ones(n, dtype=torch.float32, device=dev)

        self._joint_pos_target = self.robot.data.default_joint_pos.torch.clone()
        self._prev_joint_pos_target = self._joint_pos_target.clone()
        self._apply_substep = 0
        self._filtered_actions = _z(n, len(ACTIVE_JOINT_NAMES))

        # Frame-stacking history buffers (filled cleanly on reset before first observation).
        self._obs_stack = max(1, int(self.cfg.obs_stack))
        self._obs_hist_step: int = -1
        self._obs_hist_needs_init = torch.ones(n, dtype=torch.bool, device=dev)
        self._policy_obs_hist = _z(n, self._obs_stack, self.cfg.observation_space // self._obs_stack)
        if self.cfg.enable_tactile_obs:
            map_hw = MAP_SIZE // self.cfg.tactile_pool_size
            self._tactile_obs_hist = _z(n, self._obs_stack, 2, map_hw, map_hw)
            self._last_tactile_depth_m = _z(n, 2, map_hw, map_hw)
        else:
            self._tactile_obs_hist, self._last_tactile_depth_m = None, None
        self._critic_obs_hist = (
            _z(n, self._obs_stack, self.cfg.state_space // self._obs_stack) if self.cfg.state_space > 0 else None
        )
        self._current_tilt_max_deg = min(float(self.cfg.reset_tilt_start_deg), float(self.cfg.reset_tilt_max_deg))
        self._current_non_hex_frac, self._current_torque_scale = 0.0, 0.0

    # Curriculum progress, Domain Randomization & Point-Contact Raycast Maps

    def _global_env_steps(self) -> float:
        world_size = (
            int(torch.distributed.get_world_size())
            if (torch.distributed.is_available() and torch.distributed.is_initialized())
            else 1
        )
        return float(self.common_step_counter * self.num_envs * world_size)

    def _window_frac(self, window: tuple[float, float] | None) -> float:
        if window is None or float(window[1]) <= float(window[0]):
            return 1.0
        lo, hi = float(window[0]), float(window[1])
        return max(0.0, min(1.0, (self._global_env_steps() - lo) / (hi - lo)))

    def _init_domain_randomization(self) -> None:
        """Bind per-env Newton shape tables for friction DR and point-contact raycast queries."""
        cfg = self.cfg
        self._has_grip_friction_dr = cfg.grip_friction_range[1] > cfg.grip_friction_range[0]
        self._has_bolt_friction_dr = cfg.bolt_friction_range[1] > cfg.bolt_friction_range[0]
        self._has_screw_torque_dr = cfg.screw_torque_range_nm[1] > 0.0

        model = self.sim.backend_manager.backend.model
        shape_world = model.shape_world.numpy()
        shape_labels = [str(lbl) for lbl in model.shape_label]

        def _bind_table(fragments: Sequence[str]) -> torch.Tensor:
            table = [[-1] * len(fragments) for _ in range(self.num_envs)]
            for s_idx, lbl in enumerate(shape_labels):
                w = int(shape_world[s_idx])
                if 0 <= w < self.num_envs:
                    for col, frag in enumerate(fragments):
                        if frag in lbl:
                            table[w][col] = s_idx
                            break
            return torch.tensor(table, dtype=torch.int32, device=self.device)

        self._dr_pad_shapes = _bind_table(("/thumb_pad", "/index_pad"))
        self._dr_nut_shapes = _bind_table([f"/{nut_prim_name(s.name)}/" for s in self._specs])
        self._dr_bolt_shapes = _bind_table([f"/{bolt_prim_name(s.name)}/" for s in self._specs])

        # Direct MuJoCo-Warp geom_friction indices so per-episode friction DR updates GPU state in place.
        self._direct_geom_friction = False
        self._mjw_geom_friction: torch.Tensor | None = None
        self._dr_pad_geoms = self._dr_nut_geoms = self._dr_bolt_geoms = None
        solver = self.sim.backend_manager.backend.solver
        if (
            isinstance(solver, SolverMuJoCo)
            and solver.mjw_model is not None
            and solver.mjc_geom_to_newton_shape is not None
        ):
            gf_torch = wp.to_torch(solver.mjw_model.geom_friction)
            if gf_torch.shape[0] >= self.num_envs:
                m2n_np = solver.mjc_geom_to_newton_shape.numpy()
                world_maps = [
                    {int(s_id): g_id for g_id, s_id in enumerate(m2n_np[w]) if s_id >= 0} for w in range(self.num_envs)
                ]

                def _shapes_to_geoms(shape_tbl: torch.Tensor) -> torch.Tensor:
                    s_np = shape_tbl.cpu().numpy()
                    g_np = np.array([[world_maps[w].get(int(s), -1) for s in s_np[w]] for w in range(self.num_envs)])
                    return torch.tensor(g_np, dtype=torch.long, device=self.device)

                pad_g, nut_g, bolt_g = (
                    _shapes_to_geoms(self._dr_pad_shapes),
                    _shapes_to_geoms(self._dr_nut_shapes),
                    _shapes_to_geoms(self._dr_bolt_shapes),
                )
                if bool((pad_g >= 0).all() and (nut_g >= 0).all() and (bolt_g >= 0).all()):
                    self._mjw_geom_friction = gf_torch
                    self._dr_pad_geoms, self._dr_nut_geoms, self._dr_bolt_geoms = pad_g, nut_g, bolt_g
                    self._direct_geom_friction = True

    def _init_raycast_tactile(self, layouts: dict[str, np.ndarray]) -> None:
        """Upload taxel geometry to GPU for Warp raycast penetration maps (point-contact tactile)."""
        pool = int(self.cfg.tactile_pool_size)
        map_w = MAP_SIZE // pool
        pad_data = []
        for key in ("thumb", "finger"):
            pts = np.asarray(layouts[f"{key}_points"], dtype=np.float32)
            inw = -np.asarray(layouts[f"{key}_normals"], dtype=np.float32)
            rows, cols = np.nonzero(np.asarray(layouts[f"{key}_mask"], dtype=bool))
            pad_data.append((pts, inw, ((rows // pool) * map_w + (cols // pool)).astype(np.int32)))

        max_t = max(len(p[0]) for p in pad_data)
        pts_arr = np.zeros((2, max_t, 3), dtype=np.float32)
        inw_arr = np.zeros((2, max_t, 3), dtype=np.float32)
        cell_arr = np.full((2, max_t), -1, dtype=np.int32)
        for p, (pts, inw, cells) in enumerate(pad_data):
            pts_arr[p, : len(pts)], inw_arr[p, : len(pts)], cell_arr[p, : len(pts)] = pts, inw, cells

        wp_dev = wp.device_from_torch(self.device)
        self._rc_taxel_pts = wp.array(pts_arr, dtype=wp.vec3, device=wp_dev)
        self._rc_taxel_inw = wp.array(inw_arr, dtype=wp.vec3, device=wp_dev)
        self._rc_taxel_cell = wp.array(cell_arr, dtype=wp.int32, device=wp_dev)
        self._rc_num_taxels = max_t
        self._rc_out_buf = torch.zeros((self.num_envs, 2, map_w * map_w), dtype=torch.float32, device=self.device)

    def _eval_raycast_tactile_depth_m(self) -> torch.Tensor:
        """Evaluate point-contact raycast penetration depth ``(N, 2, H, W)`` [m] against active nuts."""
        backend = self.sim.backend_manager.backend
        model, state = backend.model, backend.state_0
        body_pos_w, body_quat_w = self.robot.data.body_pos_w.torch, self.robot.data.body_quat_w.torch
        pad_pos = torch.stack(
            (body_pos_w[:, self._thumb_body_idx], body_pos_w[:, self._index_body_idx]), dim=1
        ).contiguous()
        pad_quat = torch.stack(
            (body_quat_w[:, self._thumb_body_idx], body_quat_w[:, self._index_body_idx]), dim=1
        ).contiguous()
        active_shapes = self._dr_nut_shapes[self._env_arange, self.active_nut_idx].contiguous()
        self._rc_out_buf.zero_()

        wp.launch(
            _raycast_penetration_pool_kernel,
            dim=(self.num_envs, 2, self._rc_num_taxels),
            inputs=[
                wp.from_torch(pad_pos, dtype=wp.vec3),
                wp.from_torch(pad_quat, dtype=wp.quat),
                self._rc_taxel_pts,
                self._rc_taxel_inw,
                self._rc_taxel_cell,
                wp.from_torch(active_shapes, dtype=wp.int32),
                state.body_q,
                model.shape_body,
                model.shape_transform,
                model.shape_scale,
                model.shape_source_ptr,
                float(self.cfg.tactile_reference_search_m),
                wp.from_torch(self._rc_out_buf, dtype=wp.float32),
            ],
            device=wp.device_from_torch(self.device),
        )
        map_hw = MAP_SIZE // self.cfg.tactile_pool_size
        return self._rc_out_buf.view(self.num_envs, 2, map_hw, map_hw)

    def _bind_thread_friction(self) -> None:
        """Bind each nut free joint's axial spin DOF in MuJoCo for implicit Coulomb thread resistance."""
        backend = self.sim.backend_manager.backend
        solver = backend.solver
        if not isinstance(solver, SolverMuJoCo) or solver.mj_model is None or solver.mjw_model is None:
            raise RuntimeError("Thread resistance torque DR requires Newton's SolverMuJoCo backend.")
        model = backend.model
        body_world = model.body_world.numpy()
        mjc_body_to_newton = solver.mjc_body_to_newton.numpy()[0]
        dofs = []
        for spec in self._specs:
            suffix = f"/{nut_prim_name(spec.name)}"
            bodies = [b for b, lbl in enumerate(model.body_label) if body_world[b] == 0 and str(lbl).endswith(suffix)]
            if len(bodies) != 1:
                raise RuntimeError(f"Expected one world-0 Newton body ending in {suffix!r}, found {bodies}.")
            mjc_body = int(np.flatnonzero(mjc_body_to_newton == bodies[0])[0])
            jnt = int(solver.mj_model.body_jntadr[mjc_body])
            if jnt < 0 or int(solver.mj_model.jnt_type[jnt]) != 0:
                raise RuntimeError(f"{suffix} is not on a MuJoCo free joint.")
            dofs.append(int(solver.mj_model.body_dofadr[mjc_body]) + 5)
        self._nut_spin_dofs = torch.tensor(dofs, dtype=torch.long, device=self.device)
        substep_dt = float(self.cfg.sim.dt) / max(1, int(self.cfg.sim.physics.num_substeps))
        wp.to_torch(solver.mjw_model.dof_solref)[:, self._nut_spin_dofs] = torch.tensor(
            [2.0 * substep_dt, 1.0], device=self.device
        )
        wp.to_torch(solver.mjw_model.dof_solimp)[:, self._nut_spin_dofs] = torch.tensor(
            [0.9999, 0.9999, 0.001, 0.5, 2.0], device=self.device
        )
        self._dof_frictionloss = wp.to_torch(solver.mjw_model.dof_frictionloss)

    def _apply_thread_friction(self) -> None:
        if self._nut_spin_dofs is None:
            self._bind_thread_friction()
        active_engaged = self.nut_engaged & (self._nut_slots.unsqueeze(0) == self.active_nut_idx.unsqueeze(-1))
        self._dof_frictionloss[: self.num_envs, self._nut_spin_dofs] = torch.where(
            active_engaged, self.env_screw_torque_nm.unsqueeze(-1), 0.0
        )

    def _write_shape_friction(
        self,
        env_ids: torch.Tensor,
        mu: torch.Tensor,
        *,
        primary_shapes: torch.Tensor,
        primary_geoms: torch.Tensor | None,
        slide_only_shapes: torch.Tensor | None = None,
        slide_only_geoms: torch.Tensor | None = None,
    ) -> bool:
        """Write sliding/torsional/rolling friction to Newton shapes and (when available) MuJoCo-Warp geoms."""
        model = self.sim.backend_manager.backend.model
        if model is None:
            return False
        mu_col = mu.unsqueeze(-1)
        mu_tors = mu_col * (0.5 * self._across_flats_m.unsqueeze(0))
        mu_roll = mu_col * (2.0 * self._nut_height_m.unsqueeze(0))
        shape_mu = wp.to_torch(model.shape_material_mu)
        prim_s = primary_shapes[env_ids].long()
        shape_mu[prim_s] = mu_col.expand_as(prim_s)
        if slide_only_shapes is not None:
            slide_s = slide_only_shapes[env_ids].long()
            shape_mu[slide_s] = mu_col.expand_as(slide_s)
        if model.shape_material_mu_torsional is not None:
            wp.to_torch(model.shape_material_mu_torsional)[prim_s] = mu_tors
        if model.shape_material_mu_rolling is not None:
            wp.to_torch(model.shape_material_mu_rolling)[prim_s] = mu_roll
        if not self._direct_geom_friction:
            return True
        gf, env_col = self._mjw_geom_friction, env_ids.unsqueeze(-1)
        if slide_only_geoms is not None:
            slide_g = slide_only_geoms[env_ids]
            gf[env_col, slide_g, 0] = mu_col.expand_as(slide_g)
        prim_g = primary_geoms[env_ids]
        gf[env_col, prim_g, 0], gf[env_col, prim_g, 1], gf[env_col, prim_g, 2] = (
            mu_col.expand_as(prim_g),
            mu_tors,
            mu_roll,
        )
        return False

    def _reset_domain_randomization(self, env_ids: torch.Tensor) -> None:
        """Sample per-episode friction DR and curriculum-ramped thread resistance torque."""
        m = int(env_ids.numel())
        if m == 0:
            return
        cfg, dev = self.cfg, self.device
        shape_changed = False

        if self._has_grip_friction_dr:
            g_lo, g_hi = cfg.grip_friction_range
            mu_grip = g_lo + torch.rand((m,), dtype=torch.float32, device=dev) * (g_hi - g_lo)
            self.env_grip_friction[env_ids] = mu_grip
            shape_changed |= self._write_shape_friction(
                env_ids,
                mu_grip,
                primary_shapes=self._dr_nut_shapes,
                primary_geoms=self._dr_nut_geoms,
                slide_only_shapes=self._dr_pad_shapes,
                slide_only_geoms=self._dr_pad_geoms,
            )

        if self._has_bolt_friction_dr:
            b_lo, b_hi = cfg.bolt_friction_range
            mu_bolt = b_lo + torch.rand((m,), dtype=torch.float32, device=dev) * (b_hi - b_lo)
            self.env_bolt_friction[env_ids] = mu_bolt
            shape_changed |= self._write_shape_friction(
                env_ids, mu_bolt, primary_shapes=self._dr_bolt_shapes, primary_geoms=self._dr_bolt_geoms
            )

        if shape_changed:
            self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

        if self._has_screw_torque_dr:
            self._current_torque_scale = self._window_frac(cfg.screw_torque_ramp_env_steps)
            t_lo, t_hi = cfg.screw_torque_range_nm
            tau_raw = (
                t_lo + torch.rand((m,), dtype=torch.float32, device=dev) * (t_hi - t_lo)
            ) * self._current_torque_scale
            act = self.active_nut_idx[env_ids]
            if cfg.screw_torque_ref_diameter_m > 0.0:
                tau_raw = tau_raw * self._major_diam_m[act] / float(cfg.screw_torque_ref_diameter_m)
            tau_cap = (
                2.0
                * self.env_grip_friction[env_ids]
                * float(cfg.screw_max_pinch_force_n)
                * (0.5 * self._across_flats_m[act])
            )
            self.env_screw_torque_nm[env_ids] = torch.minimum(tau_raw, tau_cap)
        else:
            self._current_torque_scale = 0.0
            self.env_screw_torque_nm[env_ids] = 0.0

    # Action handling (delta joint targets with EMA & slew-rate limit)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_joint_pos_target.copy_(self._joint_pos_target)
        self._apply_substep = 0
        alpha = float(self.cfg.action_ema_alpha)
        self._filtered_actions.mul_(1.0 - alpha).add_(actions.clamp(-1.0, 1.0), alpha=alpha)
        self.actions = self._filtered_actions.clone()

        cur_active = self._joint_pos_target[:, self._active_joint_ids]
        self._joint_pos_target[:, self._active_joint_ids] = (
            cur_active + self._filtered_actions * self._step_delta
        ).clamp(self._active_lo, self._active_hi)

    def _apply_action(self) -> None:
        decimation = max(1, int(self.cfg.decimation))
        self._apply_substep += 1
        if decimation > 1:
            frac = min(self._apply_substep, decimation) / float(decimation)
            cmd = self._prev_joint_pos_target + frac * (self._joint_pos_target - self._prev_joint_pos_target)
        else:
            cmd = self._joint_pos_target
        self.robot.actuators.target_command.set_position_index(value=cmd)
        if self._has_screw_torque_dr:
            self._apply_thread_friction()

    # Intermediate kinematics & thread-turn tracking

    def _refresh_task_state(self, *, advance_turns: bool = False) -> None:
        origins = self.scene.env_origins
        body_pos_w, body_quat_w = self.robot.data.body_pos_w.torch, self.robot.data.body_quat_w.torch

        self.palm_pos = body_pos_w[:, self._palm_body_idx] - origins
        self.palm_rot = body_quat_w[:, self._palm_body_idx]
        th_pos, th_rot = body_pos_w[:, self._thumb_body_idx] - origins, body_quat_w[:, self._thumb_body_idx]
        ix_pos, ix_rot = body_pos_w[:, self._index_body_idx] - origins, body_quat_w[:, self._index_body_idx]
        self.thumb_pad_pos = th_pos + quat_apply(th_rot, self._thumb_local_pt.expand_as(th_pos))
        self.index_pad_pos = ix_pos + quat_apply(ix_rot, self._index_local_pt.expand_as(ix_pos))
        self.thumb_pad_rot, self.index_pad_rot = th_rot, ix_rot
        self.pinch_centre_pos = 0.5 * (self.thumb_pad_pos + self.index_pad_pos)

        for idx, nut in enumerate(self.nuts):
            self.nut_pos[:, idx] = nut.data.root_pos_w.torch - origins
            self.nut_rot[:, idx] = nut.data.root_quat_w.torch
            self.nut_lin_vel[:, idx] = nut.data.root_lin_vel_w.torch
            self.nut_ang_vel[:, idx] = nut.data.root_ang_vel_w.torch

        self.nut_engaged, self.nut_axial_depth_m, self.nut_radial_dist_m = nut_engaged_on_bolt(
            self.nut_pos,
            self.nut_rot,
            self.bolt_pos,
            self._major_diam_m,
            self._bolt_height_m,
            self._flange_height_m,
            self._nut_height_m,
            self.cfg.engage_radial_tolerance_m,
            self.cfg.engage_max_tilt_rad,
        )

        if advance_turns:
            baseline, turns, turns_best, turns_gain, prev_rot, yaw_turns = advance_screw_turns(
                self.nut_engaged,
                self.nut_prev_engaged,
                self.nut_axial_depth_m,
                self._pitch_m,
                self.nut_depth_baseline_m,
                self.nut_screw_turns,
                self.nut_screw_turns_best,
                self.nut_rot,
                self.nut_prev_rot,
                self.nut_yaw_turns,
            )
            prev_engaged = self.nut_engaged
            if self.cfg.reset_settle_steps > 0:
                settling = (self.episode_length_buf < self.cfg.reset_settle_steps).unsqueeze(-1)
                settled_base = torch.where(
                    self.nut_engaged, self.nut_axial_depth_m, torch.full_like(self.nut_axial_depth_m, -1.0)
                )
                baseline = torch.where(settling, settled_base, baseline)
                turns = torch.where(settling, torch.zeros_like(turns), turns)
                turns_best = torch.where(settling, torch.zeros_like(turns_best), turns_best)
                turns_gain = torch.where(settling, torch.zeros_like(turns_gain), turns_gain)
                yaw_turns = torch.where(settling, torch.zeros_like(yaw_turns), yaw_turns)
                prev_rot = torch.where(settling.unsqueeze(-1), self.nut_rot, prev_rot)
                prev_engaged = torch.where(settling, False, prev_engaged)

            self.nut_depth_baseline_m, self.nut_screw_turns, self.nut_screw_turns_best = baseline, turns, turns_best
            self.nut_screw_turns_gain, self.nut_yaw_turns = turns_gain, yaw_turns
            self.nut_prev_rot.copy_(prev_rot)
            self.nut_prev_engaged.copy_(prev_engaged)
            self.nut_screwed = self.nut_screwed | (self.nut_engaged & (turns >= self.cfg.target_screw_turns))

        active_nut_p = self.nut_pos[self._env_arange, self.active_nut_idx]
        self.thumb_nut_dist = torch.linalg.vector_norm(self.thumb_pad_pos - active_nut_p, dim=-1)
        self.index_nut_dist = torch.linalg.vector_norm(self.index_pad_pos - active_nut_p, dim=-1)
        self.screw_gate = grip_tanh_gate(
            torch.maximum(self.thumb_nut_dist, self.index_nut_dist),
            self.cfg.screw_gate_inflection_m,
            self.cfg.screw_gate_sigma_m,
        )

    # Observations, rewards, terminations, resets

    @staticmethod
    def _apply_bounded_noise(
        pos: torch.Tensor, bias: torch.Tensor, max_err: float, *, jitter_std: float | None = None
    ) -> torch.Tensor:
        if max_err <= 0.0:
            return pos
        j_std = 0.2 * max_err if jitter_std is None else float(jitter_std)
        noise = bias + j_std * torch.randn_like(pos)
        scale = (max_err / torch.linalg.vector_norm(noise, dim=-1, keepdim=True).clamp(min=1.0e-8)).clamp(max=1.0)
        return pos + noise * scale

    def _seen_bolt_tip_pos(self) -> torch.Tensor:
        bolt_tip = self.bolt_tip_pos[self._env_arange, self.active_nut_idx].clone()
        if self._num_nuts > 1:
            bolt_tip[:, 2] = self.bolt_pos[self._env_arange, self.active_nut_idx, 2] + self._mean_bolt_tip_offset
        return self._apply_bounded_noise(bolt_tip, self.bolt_pos_bias, float(self.cfg.bolt_pos_noise_m))

    def _seen_nut_pos(self) -> torch.Tensor:
        return self._apply_bounded_noise(
            self.nut_pos[self._env_arange, self.active_nut_idx],
            self.coarse_vision_bias,
            float(self.cfg.coarse_vision_max_error_m),
            jitter_std=float(self.cfg.coarse_vision_jitter_m),
        )

    def _relative_target_obs(self, target_pos: torch.Tensor) -> torch.Tensor:
        """Pack env-local pos, palm-frame vector, env-local fingertip vectors, and fingertip distances (14 dims)."""
        th_rel, ix_rel = self.thumb_pad_pos - target_pos, self.index_pad_pos - target_pos
        palm_rel = quat_apply_inverse(self.palm_rot, target_pos - self.palm_pos)
        th_d = torch.linalg.vector_norm(th_rel, dim=-1, keepdim=True)
        ix_d = torch.linalg.vector_norm(ix_rel, dim=-1, keepdim=True)
        return torch.cat((target_pos, palm_rel, th_rel, ix_rel, th_d, ix_d), dim=-1)

    def _build_privileged_state(self) -> torch.Tensor:
        ea, act = self._env_arange, self.active_nut_idx
        nut_p, nut_q = self.nut_pos[ea, act], self.nut_rot[ea, act]
        nut_lv, nut_av, bolt_tip = self.nut_lin_vel[ea, act], self.nut_ang_vel[ea, act], self.bolt_tip_pos[ea, act]

        palm_q_conj, nut_q_conj = quat_conjugate(self.palm_rot), quat_conjugate(nut_q)
        th_to_nut, ix_to_nut = self.thumb_pad_pos - nut_p, self.index_pad_pos - nut_p
        th_to_bolt, ix_to_bolt = self.thumb_pad_pos - bolt_tip, self.index_pad_pos - bolt_tip

        qx, qy, qz, qw = nut_q[:, 0], nut_q[:, 1], nut_q[:, 2], nut_q[:, 3]
        level_cos = (1.0 - 2.0 * (qx * qx + qy * qy)).abs().clamp(0.0, 1.0 - 1.0e-7)
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        across = self.thumb_pad_pos[:, :2] - self.index_pad_pos[:, :2]
        phase = self._nut_symmetry[act] * (yaw - torch.atan2(across[:, 1], across[:, 0]))

        turns_best = self.nut_screw_turns_best[ea, act]
        scalars = torch.stack(
            (
                self.nut_engaged[ea, act].float(),
                self.nut_axial_depth_m[ea, act],
                self.nut_depth_baseline_m[ea, act],
                self.nut_radial_dist_m[ea, act],
                level_cos,
                self.nut_yaw_turns[ea, act],
                -nut_av[:, 2],
                self.nut_screw_turns[ea, act],
                turns_best,
                (self.cfg.target_screw_turns - turns_best).clamp(min=0.0),
                self.nut_screwed[ea, act].float(),
                self.screw_gate,
                1.0 - self.episode_length_buf.float() / float(max(1, self.max_episode_length)),
                self.reset_tilt_rad,
                torch.acos(level_cos),
                torch.sin(phase),
                torch.cos(phase),
                self._major_diam_m[act],
                self._pitch_m[act],
                self._across_flats_m[act],
                self._nut_height_m[act],
                self._outer_radius_m[act],
            ),
            dim=-1,
        )
        dr_scalars = torch.stack((self.env_grip_friction, self.env_bolt_friction, self.env_screw_torque_nm), dim=-1)
        parts = (
            nut_p,
            nut_q,
            nut_lv,
            nut_av,
            quat_apply_inverse(self.palm_rot, nut_p - self.palm_pos),
            quat_mul(palm_q_conj, nut_q),
            bolt_tip,
            quat_apply_inverse(self.palm_rot, bolt_tip - self.palm_pos),
            nut_p - self.pinch_centre_pos,
            bolt_tip - nut_p,
            th_to_nut,
            ix_to_nut,
            self.thumb_nut_dist.unsqueeze(-1),
            self.index_nut_dist.unsqueeze(-1),
            quat_apply_inverse(nut_q, th_to_nut),
            quat_apply_inverse(nut_q, ix_to_nut),
            quat_mul(nut_q_conj, self.thumb_pad_rot),
            quat_mul(nut_q_conj, self.index_pad_rot),
            th_to_bolt,
            ix_to_bolt,
            torch.linalg.vector_norm(th_to_bolt, dim=-1, keepdim=True),
            torch.linalg.vector_norm(ix_to_bolt, dim=-1, keepdim=True),
            scalars,
            self._style_onehot[act],
            dr_scalars,
            self.bolt_pos_bias,
            self.coarse_vision_bias,
            torch.nn.functional.one_hot(act, num_classes=self._num_nuts).float(),
        )
        return torch.cat(parts, dim=-1)

    def _push_obs_history(self, hist: torch.Tensor, frame: torch.Tensor, *, roll: bool) -> torch.Tensor:
        """Update per-env frame stack without host syncs: roll once per step, refill freshly reset envs."""
        if self._obs_stack == 1:
            return frame
        mask = self._obs_hist_needs_init.view(self.num_envs, *([1] * frame.ndim))
        expanded = frame.unsqueeze(1).expand_as(hist)
        if roll:
            shifted = torch.cat((hist[:, 1:], frame.unsqueeze(1)), dim=1)
            hist.copy_(torch.where(mask, expanded, shifted))
        else:
            hist.copy_(torch.where(mask, expanded, hist))
        out = hist.reshape(self.num_envs, -1, *frame.shape[2:]) if frame.ndim >= 3 else hist.reshape(self.num_envs, -1)
        # Return an owned copy so RSL-RL's transition buffer is not mutated in place on the next step.
        return out.clone()

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._refresh_task_state()
        q_pos = self.robot.data.joint_pos.torch[:, self._active_joint_ids]
        q_vel = self.robot.data.joint_vel.torch[:, self._active_joint_ids]
        q_err = self._joint_pos_target[:, self._active_joint_ids] - q_pos
        prop_parts = (
            _unscale(q_pos, self._active_lo, self._active_hi),
            _unscale(q_vel, -self._active_vel_lim, self._active_vel_lim),
            q_err,
            self.actions,
            self.palm_pos,
            self.palm_rot,
            self.thumb_pad_pos,
            self.index_pad_pos,
            self.thumb_pad_rot,
            self.index_pad_rot,
            self.pinch_centre_pos,
        )
        prop = torch.cat(prop_parts, dim=-1)

        seen_bolt = self._seen_bolt_tip_pos()
        bolt_obs = self._relative_target_obs(seen_bolt)
        gt_state = torch.nan_to_num(self._build_privileged_state(), nan=0.0, posinf=10.0, neginf=-10.0)

        tactile_maps: torch.Tensor | None = None
        if self.cfg.enable_privileged_policy_obs and not self.cfg.enable_tactile_obs:
            policy_parts: tuple[torch.Tensor, ...] = (prop, bolt_obs, gt_state)
        else:
            seen_nut = self._seen_nut_pos()
            ix_gate, th_gate = (
                grip_tanh_gate(
                    torch.linalg.vector_norm(pad - seen_nut, dim=-1),
                    self.cfg.screw_gate_inflection_m,
                    self.cfg.screw_gate_sigma_m,
                )
                for pad in (self.index_pad_pos, self.thumb_pad_pos)
            )
            coarse_vision_obs = torch.cat(
                (
                    self._relative_target_obs(seen_nut),
                    seen_bolt - seen_nut,
                    torch.stack((ix_gate, th_gate, torch.minimum(ix_gate, th_gate)), dim=-1),
                ),
                dim=-1,
            )
            if self.cfg.enable_tactile_obs:
                use_sharpa = self.cfg.tactile_encoding == "sharpa"
                full_scale_m = SHARPA_SENSOR_MAX_M if use_sharpa else float(self.cfg.tactile_full_scale_m)
                if self.cfg.hydroelastic_contact:
                    depth_maps = torch.stack(
                        (
                            self.tactile_thumb.data.deformation_map.torch[:, 0],
                            self.tactile_index.data.deformation_map.torch[:, 0],
                        ),
                        dim=1,
                    )
                else:
                    depth_maps = self._eval_raycast_tactile_depth_m()
                clean_depth = torch.nan_to_num(depth_maps, nan=0.0, posinf=full_scale_m, neginf=0.0).clamp(min=0.0)
                self._last_tactile_depth_m.copy_(clean_depth)
                tactile_maps = (
                    sharpa_levels_from_depth(clean_depth)
                    if use_sharpa
                    else (clean_depth / full_scale_m).clamp(0.0, 1.0)
                )
                patch_levels = depth_from_sharpa_levels(tactile_maps) / full_scale_m if use_sharpa else tactile_maps
                cell_meta = (
                    (self._thumb_cell_pts, self._thumb_cell_area_m2),
                    (self._index_cell_pts, self._index_cell_area_m2),
                )
                patches = [
                    compute_patch_features(
                        patch_levels[:, i],
                        pts,
                        cell_area_m2=area,
                        full_scale_m=full_scale_m,
                        pad_stiffness_pa_m=self.cfg.pad_kh,
                    )
                    for i, (pts, area) in enumerate(cell_meta)
                ]
                policy_parts = (prop, bolt_obs, coarse_vision_obs, *patches)
            else:
                policy_parts = (prop, bolt_obs, coarse_vision_obs)

        roll = self.common_step_counter != self._obs_hist_step
        self._obs_hist_step = self.common_step_counter
        policy_frame = torch.nan_to_num(torch.cat(policy_parts, dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
        obs: dict[str, torch.Tensor] = {
            "policy": self._push_obs_history(self._policy_obs_hist, policy_frame, roll=roll)
        }
        if tactile_maps is not None:
            obs["tactile"] = self._push_obs_history(self._tactile_obs_hist, tactile_maps, roll=roll)
        if self._critic_obs_hist is not None:
            obs["critic"] = self._push_obs_history(self._critic_obs_hist, gt_state, roll=roll)
        self._obs_hist_needs_init.fill_(False)
        return obs

    def _get_rewards(self) -> torch.Tensor:
        ea, act = self._env_arange, self.active_nut_idx
        screw_rew = self.cfg.screw_progress_reward_scale * self.nut_screw_turns_gain[ea, act] * self.screw_gate

        flat_radius = 0.5 * self._across_flats_m[act]
        th_d = (self.thumb_nut_dist - flat_radius).clamp(min=0.0)
        ix_d = (self.index_nut_dist - flat_radius).clamp(min=0.0)
        sig = self.cfg.reach_distance_sigma_m
        reach_rew = self.cfg.reach_reward_scale * (1.0 - 0.5 * (torch.tanh(th_d / sig) + torch.tanh(ix_d / sig)))

        total_rew = torch.nan_to_num(screw_rew + reach_rew, nan=0.0, posinf=0.0, neginf=0.0)
        total_rew = torch.where(self._last_nonfinite, torch.zeros_like(total_rew), total_rew)

        turns = torch.nan_to_num(self.nut_screw_turns[ea, act], nan=0.0)
        turns_best = torch.nan_to_num(self.nut_screw_turns_best[ea, act], nan=0.0)
        engaged = self.nut_engaged[ea, act]
        log = {
            "screw_turns": turns.mean(),
            "screw_turns_best": turns_best.mean(),
            "engaged_frac": engaged.float().mean(),
            "screw_reward": torch.nan_to_num(screw_rew, nan=0.0).mean(),
            "reach_reward": torch.nan_to_num(reach_rew, nan=0.0).mean(),
            "reset_tilt_max_deg": torch.tensor(self._current_tilt_max_deg, dtype=torch.float32, device=self.device),
            "non_hex_frac": torch.tensor(self._current_non_hex_frac, dtype=torch.float32, device=self.device),
            "screw_torque_mnm": self.env_screw_torque_nm.mean() * 1.0e3,
            "grip_friction": self.env_grip_friction.mean(),
            "bolt_friction": self.env_bolt_friction.mean(),
        }
        done_valid = self.reset_buf & ~self._last_nonfinite
        if bool(done_valid.any()):
            log["final_screw_turns"] = turns[done_valid].mean()
            log["final_screw_turns_best"] = turns_best[done_valid].mean()
            log["final_engaged_frac"] = engaged[done_valid].float().mean()
        if self.cfg.enable_tactile_obs and self._last_tactile_depth_m is not None:
            for i, name in enumerate(("tactile_thumb_peak_mm", "tactile_index_peak_mm")):
                log[name] = torch.nan_to_num(
                    self._last_tactile_depth_m[:, i].amax(dim=(-2, -1)).mean() * 1.0e3, nan=0.0
                )
        self.extras["log"] = log
        nan_vec = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.extras["final"] = {
            "screw_turns": torch.where(self._last_nonfinite, nan_vec, turns_best),
            "screw_turns_final": torch.where(self._last_nonfinite, nan_vec, turns),
            "engaged": engaged.float().clone(),
        }
        return total_rew

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_task_state(advance_turns=True)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        active_nut_pos = self.nut_pos[self._env_arange, self.active_nut_idx]
        nonfinite = (
            ~torch.isfinite(active_nut_pos).all(dim=-1)
            | ~torch.isfinite(self.thumb_pad_pos).all(dim=-1)
            | ~torch.isfinite(self.index_pad_pos).all(dim=-1)
            | wp.to_torch(self.sim.backend_manager.get_non_finite_worlds())[: self.num_envs]
        )
        self._last_nonfinite = nonfinite
        tx, ty, _ = TABLE_POS_E
        hx, hy = 0.5 * TABLE_SIZE_M[0], 0.5 * TABLE_SIZE_M[1]
        off_table = (
            (active_nut_pos[:, 0] < tx - hx)
            | (active_nut_pos[:, 0] > tx + hx)
            | (active_nut_pos[:, 1] < ty - hy)
            | (active_nut_pos[:, 1] > ty + hy)
            | (active_nut_pos[:, 2] < self.cfg.bolt_base_pos_e[2] - 0.04)
        )
        return off_table | (self.index_nut_dist > self.cfg.max_tip_nut_distance_m) | nonfinite, time_out

    def _pinch_ik_on_bolt(self, env_ids: torch.Tensor, q: torch.Tensor, targets_w: torch.Tensor) -> torch.Tensor:
        """Damped position IK on arm, thumb, and index for both palmar pad contact points."""
        m = int(env_ids.numel())
        if m == 0:
            return q
        offsets = self._pinch_pad_offsets.unsqueeze(0).expand(m, -1, -1).reshape(m * 2, 3)
        damping_sq, max_step_m = 0.02**2, 0.025
        for _ in range(_RESET_FINGERTIP_IK_ITERS):
            # write_joint_position_to_sim_index invalidates per-env FK; body poses and Jacobians refresh lazily.
            pos = self.robot.data.body_pos_w.torch[env_ids][:, self._pinch_pad_body_ids]
            quat = self.robot.data.body_quat_w.torch[env_ids][:, self._pinch_pad_body_ids]
            offset_w = quat_apply(quat.reshape(-1, 4), offsets).view(m, 2, 3)
            error = targets_w - (pos + offset_w)
            err_norm = torch.linalg.vector_norm(error, dim=-1)
            active = (err_norm >= _RESET_FINGERTIP_IK_TOLERANCE_M).unsqueeze(-1)
            jac = self.robot.data.body_link_jacobian_w.torch[env_ids]
            rows = [
                jac[:, jb][:, :3, self._pinch_ik_jac_cols]
                - torch.bmm(_skew_symmetric(offset_w[:, k_idx]), jac[:, jb][:, 3:, self._pinch_ik_jac_cols])
                for k_idx, jb in enumerate(self._pinch_jacobi_body_ids)
            ]
            j_lin = torch.cat(rows, dim=1)
            clamped = error * (max_step_m / err_norm.clamp(min=1.0e-9)).clamp(max=1.0).unsqueeze(-1)
            err = torch.where(active, clamped, 0.0).reshape(m, 6, 1)
            dq = (j_lin.mT @ torch.linalg.solve(j_lin @ j_lin.mT + damping_sq * self._pinch_ik_eye, err)).squeeze(-1)
            q[:, self._active_joint_ids] = (q[:, self._active_joint_ids] + dq).clamp(self._active_lo, self._active_hi)
            self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        return q

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        if env_ids is None:
            env_ids = self._env_arange
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        else:
            env_ids = env_ids.to(dtype=torch.long, device=self.device)

        super()._reset_idx(env_ids)
        m = int(env_ids.numel())
        if m == 0:
            return

        dev, origins = self.device, self.scene.env_origins[env_ids]
        zero_vel6 = torch.zeros((m, 6), dtype=torch.float32, device=dev)
        ident_quat = torch.zeros((m, 4), dtype=torch.float32, device=dev)
        ident_quat[:, 3] = 1.0

        # Sample one active nut style per episode with the non-hex shape curriculum.
        if self._hex_indices.numel() > 0 and self._non_hex_indices.numel() > 0 and self.cfg.non_hex_fraction >= 0.0:
            non_hex_p = float(self.cfg.non_hex_fraction) * self._window_frac(self.cfg.non_hex_ramp_env_steps)
            self._current_non_hex_frac = non_hex_p
            hex_pick = self._hex_indices[torch.randint(0, int(self._hex_indices.numel()), (m,), device=dev)]
            non_hex_pick = self._non_hex_indices[torch.randint(0, int(self._non_hex_indices.numel()), (m,), device=dev)]
            act_ids = torch.where(torch.rand((m,), dtype=torch.float32, device=dev) < non_hex_p, non_hex_pick, hex_pick)
        else:
            self._current_non_hex_frac = float(self._non_hex_indices.numel()) / float(max(1, self._num_nuts))
            act_ids = torch.randint(0, self._num_nuts, (m,), dtype=torch.long, device=dev)
        self.active_nut_idx[env_ids] = act_ids

        bz = self.cfg.bolt_base_pos_e[2]
        xy_jitter = (2.0 * torch.rand((m, 2), dtype=torch.float32, device=dev) - 1.0) * self.cfg.reset_bolt_xy_jitter_m
        self.bolt_pos_bias[env_ids] = (
            _sample_in_ball((m,), self.cfg.bolt_pos_noise_m, dev) if self.cfg.bolt_pos_noise_m > 0.0 else 0.0
        )
        self.coarse_vision_bias[env_ids] = (
            _sample_in_ball((m,), self.cfg.coarse_vision_bias_m, dev) if self.cfg.coarse_vision_bias_m > 0.0 else 0.0
        )
        self._reset_domain_randomization(env_ids)

        prev_act = self._prev_active_nut_idx[env_ids]
        faults = self._last_nonfinite[env_ids] | wp.to_torch(self.sim.backend_manager.get_non_finite_worlds())[env_ids]
        uninit = (~self._parked_initialized[env_ids]) | faults

        # Place active bolt at jittered XY; park newly deactivated bolts.
        active_bolt_pos = torch.tensor(self.cfg.bolt_base_pos_e, dtype=torch.float32, device=dev).expand(m, 3).clone()
        active_bolt_pos[:, :2] += xy_jitter
        for idx, bolt in enumerate(self.bolts):
            dirty = uninit | (act_ids == idx) | (prev_act == idx)
            if not bool(dirty.any()):
                continue
            d_env_ids = env_ids[dirty]
            d_m = int(d_env_ids.numel())
            pos_local = torch.where(
                (act_ids[dirty] == idx).unsqueeze(-1), active_bolt_pos[dirty], self._parked_bolt_pos[idx].expand(d_m, 3)
            )
            self.bolt_pos[d_env_ids, idx] = pos_local
            self.bolt_tip_pos[d_env_ids, idx] = pos_local
            self.bolt_tip_pos[d_env_ids, idx, 2] += self._specs[idx].bolt_tip_z_offset_m
            bolt.write_root_pose_to_sim_index(
                root_pose=torch.cat((pos_local + origins[dirty], ident_quat[:d_m]), dim=-1), env_ids=d_env_ids
            )
            bolt.write_root_velocity_to_sim_index(root_velocity=zero_vel6[:d_m], env_ids=d_env_ids)

        # Seed nominal pinch pose so FK exposes the thumb->index pinch axis for nut tilt & blind pinch IK.
        q_full = self.robot.data.default_joint_pos.torch[env_ids].clone()
        q_full[:, self._active_joint_ids] = self._base_q_active.clamp(self._active_lo, self._active_hi)
        q_full[:, self._curled_joint_ids] = self._curled_joint_vals
        self.robot.write_joint_position_to_sim_index(position=q_full, env_ids=env_ids)

        pad_pos_w = self.robot.data.body_pos_w.torch[env_ids][:, self._pinch_pad_body_ids]
        across_xy = pad_pos_w[:, 0, :2] - pad_pos_w[:, 1, :2]
        phi = torch.atan2(across_xy[:, 1], across_xy[:, 0])
        u_batch = torch.stack((torch.cos(phi), torch.sin(phi), torch.zeros_like(phi)), dim=-1)
        side = torch.stack((u_batch[:, 1], -u_batch[:, 0], torch.zeros_like(phi)), dim=-1)

        # Place active nut on bolt tip with random yaw and curriculum-ramped cross-thread tilt.
        zeros = torch.zeros(m, dtype=torch.float32, device=dev)
        yaw = (2.0 * torch.rand(m, dtype=torch.float32, device=dev) - 1.0) * math.pi
        tilt_hi = float(self.cfg.reset_tilt_max_deg)
        tilt_lo = min(float(self.cfg.reset_tilt_start_deg), tilt_hi)
        progress = (
            min(1.0, self._global_env_steps() / float(self.cfg.tilt_curriculum_steps))
            if self.cfg.tilt_curriculum_steps > 0
            else 1.0
        )
        self._current_tilt_max_deg = tilt_lo + progress * (tilt_hi - tilt_lo)
        tilt_sign = torch.where(torch.rand(m, dtype=torch.float32, device=dev) < 0.5, -1.0, 1.0)
        tilt = tilt_sign * (torch.rand(m, dtype=torch.float32, device=dev) * math.radians(self._current_tilt_max_deg))
        self.reset_tilt_rad[env_ids] = tilt.abs()
        tilt_axis = torch.cos(tilt).unsqueeze(-1) * self._z_axis + torch.sin(tilt).unsqueeze(-1) * side
        low_side = side * tilt_sign.unsqueeze(-1)
        nut_quat = quat_mul(quat_from_angle_axis(tilt, u_batch), quat_from_euler_xyz(zeros, zeros, yaw))
        ins_m, lat_m = float(self.cfg.cross_thread_insertion_m), float(self.cfg.cross_thread_lateral_m)

        for idx, nut in enumerate(self.nuts):
            dirty = uninit | (act_ids == idx) | (prev_act == idx) | (nut.data.root_pos_w.torch[env_ids, 2] < -5.0)
            if not bool(dirty.any()):
                continue
            d_env_ids = env_ids[dirty]
            d_m = int(d_env_ids.numel())
            mask = (act_ids[dirty] == idx).unsqueeze(-1)
            spec = self._specs[idx]
            tip_pos = active_bolt_pos[dirty].clone()
            tip_pos[:, 2] = bz + spec.bolt_tip_z_offset_m
            active_nut_pos = tip_pos + tilt_axis[dirty] * (0.5 * spec.nut_height_m - ins_m) + lat_m * low_side[dirty]
            pos_local = torch.where(mask, active_nut_pos, self._parked_nut_pos[idx].expand(d_m, 3))
            quat = torch.where(mask, nut_quat[dirty], ident_quat[:d_m])
            self.nut_pos[d_env_ids, idx], self.nut_rot[d_env_ids, idx] = pos_local, quat
            self.nut_lin_vel[d_env_ids, idx], self.nut_ang_vel[d_env_ids, idx] = 0.0, 0.0
            nut.write_root_pose_to_sim_index(
                root_pose=torch.cat((pos_local + origins[dirty], quat), dim=-1), env_ids=d_env_ids
            )
            nut.write_root_velocity_to_sim_index(root_velocity=zero_vel6[:d_m], env_ids=d_env_ids)

        self._prev_active_nut_idx[env_ids] = act_ids
        self._parked_initialized[env_ids] = True
        self._last_nonfinite[env_ids] = False

        # Blind 2-finger pinch IK: noisy bolt XY, mean tip Z + coarse-vision bias, max outer radius aperture.
        c_lo, c_hi = self.cfg.reset_pinch_clearance_range_m
        clearance = c_lo + torch.rand(m, dtype=torch.float32, device=dev) * (c_hi - c_lo)
        half_aperture = (self._max_outer_radius_m + float(self.cfg.bolt_pos_noise_m) + clearance).unsqueeze(-1)
        z_pinch = (self._mean_tip_nut_z_offset + self.coarse_vision_bias[env_ids, 2]).clamp(
            self._blind_z_min_offset, self._blind_z_max_offset
        )
        centre_w = active_bolt_pos + origins
        centre_w[:, :2] += self.bolt_pos_bias[env_ids, :2]
        centre_w[:, 2] += z_pinch
        q_full = self._pinch_ik_on_bolt(
            env_ids,
            q_full,
            torch.stack((centre_w + half_aperture * u_batch, centre_w - half_aperture * u_batch), dim=1),
        )
        q_full[:, self._curled_joint_ids] = self._curled_joint_vals

        self.robot.write_joint_position_to_sim_index(position=q_full, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_full), env_ids=env_ids)
        self._joint_pos_target[env_ids] = q_full
        self._prev_joint_pos_target[env_ids] = q_full
        self.robot.actuators.target_command.set_position_index(value=q_full, env_ids=env_ids)

        # Reset action filters, thread-progress accumulators & tactile sensors.
        self._filtered_actions[env_ids], self.actions[env_ids] = 0.0, 0.0
        self.nut_depth_baseline_m[env_ids], self.nut_prev_rot[env_ids] = -1.0, self.nut_rot[env_ids]
        self.nut_yaw_turns[env_ids] = self.nut_screw_turns[env_ids] = 0.0
        self.nut_screw_turns_best[env_ids] = self.nut_screw_turns_gain[env_ids] = 0.0
        self.nut_screwed[env_ids] = False
        self.nut_prev_engaged[env_ids] = False
        self._obs_hist_needs_init[env_ids] = True
        for sensor in (self.tactile_thumb, self.tactile_index):
            if sensor is not None:
                sensor.reset(env_ids=env_ids)
