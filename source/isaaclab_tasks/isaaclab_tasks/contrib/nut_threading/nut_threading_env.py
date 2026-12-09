# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct RL environment for hydroelastic tactile nut threading."""

from __future__ import annotations

import math
from collections.abc import Sequence

import gymnasium as gym
import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.sensors import TactileSensor
from newton import ModelFlags
from newton._src.geometry.raycast import map_ray_to_local

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_angle_axis, quat_from_euler_xyz, quat_mul

from .geometry import (
    advance_screw_turns,
    bolt_prim_name,
    get_metric_spec,
    grip_tanh_gate,
    nut_engaged_on_bolt,
    nut_prim_name,
)
from .nut_threading_env_cfg import (
    PAD_SOLIMP,
    SHARPA_PAD_PRIORITY,
    SHARPA_PAD_SOLREF,
    NutThreadingEnvCfg,
    make_tactile_sensor_cfgs,
)
from .pinch_ik import (
    ACTIVE_JOINT_NAMES,
    CURLED_FINGERS_RAD,
    MAP_SIZE,
    get_rizon_sharpa_asset_dir,
    load_taxel_layouts,
    pooled_pad_cell_geometry,
    solve_pinch_on_bolt_poses,
)

_PATCH_WEIGHT_FLOOR: float = 1.0e-9


def _sample_in_ball(shape: tuple[int, ...], radius: float, device: torch.device) -> torch.Tensor:
    """Sample uniformly inside a 3D Euclidean ball of radius ``radius``."""
    v = torch.randn((*shape, 3), dtype=torch.float32, device=device)
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1.0e-8)
    r = torch.rand((*shape, 1), dtype=torch.float32, device=device).pow(1.0 / 3.0) * float(radius)
    return v * (r / norm)


@wp.kernel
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
):
    """Raycast taxels along inward pad normals into each env's active nut mesh and max-pool to ``(N, 2, H*W)``."""
    env, pad, tid = wp.tid()
    cell = taxel_cell[pad, tid]
    if cell < 0:
        return
    shape = active_nut_shape[env]
    if shape < 0:
        return
    pad_to_world = wp.transform(pad_pos_w[env, pad], pad_quat_w[env, pad])
    origin = wp.transform_point(pad_to_world, taxel_points[pad, tid])
    direction = wp.transform_vector(pad_to_world, taxel_inward[pad, tid])

    shape_to_world = shape_transform[shape]
    body = shape_body[shape]
    if body >= 0:
        shape_to_world = wp.transform_multiply(body_q[body], shape_to_world)
    origin_local, direction_local = map_ray_to_local(shape_to_world, origin, direction, shape_scale[shape])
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
    """Reduce a normalized 2D tactile deformation map ``(N, H, W)`` to 7 physical patch moments.

    Returns ``(N, 7)`` containing ``[force_N, cop_x, cop_y, cop_z, contact_fraction, peak_norm, spread_m]``.
    """
    depth = levels.reshape(levels.shape[0], -1) * full_scale_m
    total_depth = depth.sum(dim=-1)
    force = pad_stiffness_pa_m * total_depth * cell_area_m2
    fraction = (depth > 0.0).float().mean(dim=-1)
    peak = depth.amax(dim=-1) / full_scale_m

    contact = (total_depth > 0.0).unsqueeze(-1)
    weight = total_depth.unsqueeze(-1).clamp(min=_PATCH_WEIGHT_FLOOR)
    cop = torch.where(contact, (depth.unsqueeze(-1) * points_local.unsqueeze(0)).sum(dim=-2) / weight, 0.0)
    offset = points_local.unsqueeze(0) - cop.unsqueeze(-2)
    variance = (depth * offset.square().sum(dim=-1)).sum(dim=-1, keepdim=True) / weight
    spread = torch.where(contact, variance.clamp(min=0.0).sqrt(), 0.0)
    return torch.cat((force.unsqueeze(-1), cop, fraction.unsqueeze(-1), peak.unsqueeze(-1), spread), dim=-1)


class NutThreadingEnv(DirectRLEnv):
    """Hydroelastic tactile nut threading on Flexiv Rizon 4s + Sharpa Wave with Newton hydroelastic pads."""

    cfg: NutThreadingEnvCfg

    def __init__(self, cfg: NutThreadingEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.sync_derived_fields()
        self._specs = tuple(get_metric_spec(s) for s in cfg.nut_sizes)
        self._num_nuts = len(self._specs)

        # Solve nominal pinch-on-bolt posture(s) and wrist translation Jacobian once on CPU.
        start_depth_mid = 0.5 * (cfg.reset_depth_range_m[0] + cfg.reset_depth_range_m[1])
        self._pinch_solutions = solve_pinch_on_bolt_poses(
            bolt_base_xyz=cfg.bolt_base_pos_e,
            nut_specs=self._specs,
            pinch_clearance_m=cfg.reset_pinch_clearance_m,
            start_depth_m=start_depth_mid,
            bolt_pos_noise_m=cfg.bolt_pos_noise_m,
        )

        # Load pre-baked hydroelastic pad meshes + SDFs once before scene cloning.
        pads_dir = get_rizon_sharpa_asset_dir() / "pads"

        def _load_pad_mesh(stem: str) -> newton.Mesh:
            with np.load(pads_dir / f"{stem}_mesh.npz") as data:
                verts, faces = data["vertices"], data["faces"]
            return newton.Mesh(
                verts,
                faces.ravel(),
                compute_inertia=False,
                sdf=newton.SDF.create_from_file(pads_dir / f"{stem}.newton_sdf.npz"),
            )

        self._thumb_pad_mesh = _load_pad_mesh("thumb")
        self._index_pad_mesh = _load_pad_mesh("4f")

        super().__init__(cfg, render_mode, **kwargs)
        self._init_task_buffers()

    # -----------------------------------------------------------------------
    # Scene setup & pre-baked hydroelastic pad attachment
    # -----------------------------------------------------------------------

    def _make_world_builder_hook(self):
        thumb_mesh, index_mesh = self._thumb_pad_mesh, self._index_pad_mesh
        pad_kh, pad_mu, pad_gap = float(self.cfg.pad_kh), float(self.cfg.pad_mu), float(self.cfg.pad_contact_gap)
        use_hydro = bool(self.cfg.hydroelastic_contact)

        def _configure_world(
            builder: newton.ModelBuilder, world_idx: int, env_position: np.ndarray, env_rotation: np.ndarray
        ) -> None:
            del env_position, env_rotation
            world = builder.current_world
            pad_cfg = newton.ModelBuilder.ShapeConfig(
                is_hydroelastic=use_hydro,
                kh=pad_kh,
                margin=0.0,
                gap=pad_gap,
                density=0.0,
                is_visible=False,
                mu=pad_mu,
            )

            def _filter_self(shapes: Sequence[int]) -> None:
                for i_idx, s_a in enumerate(shapes):
                    for s_b in shapes[i_idx + 1 :]:
                        builder.add_shape_collision_filter_pair(s_a, s_b)

            def _filter_cross(group_a: Sequence[int], group_b: Sequence[int]) -> None:
                for s_a in group_a:
                    for s_b in group_b:
                        builder.add_shape_collision_filter_pair(s_a, s_b)

            # Self-collision filtering: keep inter-finger, finger-palm, and robot-vs-fastener/table
            # contacts enabled; disable only the duplicate USD elastomers, intra-finger pairs,
            # nested ("right_hand_C_MC", "right_thumb_MC") hulls, the hydro-vs-hydro pad pair,
            # cross-size parked fastener pairs, and bolt-table / ground pairs.
            finger_shapes: dict[str, list[int]] = {f: [] for f in ("thumb", "index", "middle", "ring", "pinky")}
            body_shapes: dict[str, list[int]] = {}
            nut_shapes: list[tuple[str, int]] = []
            bolt_shapes: list[tuple[str, int]] = []
            table_shapes: list[int] = []
            ground_shapes: list[int] = []
            for shape_idx, label in enumerate(builder.shape_label):
                label_str = str(label)
                if "GroundPlane" in label_str or "CollisionPlane" in label_str:
                    ground_shapes.append(shape_idx)
                elif builder.shape_world[shape_idx] != world:
                    continue
                elif "/Nut_" in label_str:
                    nut_shapes.append((label_str.split("/Nut_", 1)[1].split("/", 1)[0], shape_idx))
                elif "/Bolt_" in label_str:
                    bolt_shapes.append((label_str.split("/Bolt_", 1)[1].split("/", 1)[0], shape_idx))
                elif "/Table/" in label_str:
                    table_shapes.append(shape_idx)
                elif "/Robot/" in label_str:
                    if "elastomer_HB1" in label_str and (
                        "right_thumb_elastomer" in label_str or "right_index_elastomer" in label_str
                    ):
                        builder.shape_flags[shape_idx] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
                        continue
                    body_idx = builder.shape_body[shape_idx]
                    if body_idx >= 0:
                        body_name = str(builder.body_label[body_idx]).rsplit("/", 1)[-1]
                        body_shapes.setdefault(body_name, []).append(shape_idx)
                        side, _, rest = body_name.partition("_")
                        finger = rest.split("_", 1)[0]
                        if side in ("left", "right") and finger in finger_shapes:
                            finger_shapes[finger].append(shape_idx)

            bolt_ids = [s for _, s in bolt_shapes]
            nut_ids = [s for _, s in nut_shapes]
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
                ("mujoco:geom_solref", SHARPA_PAD_SOLREF, True),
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

    def _init_sim(self, render_mode: str | None = None, **kwargs):
        # Size Newton's CollisionPipeline contact & triangle-pair budgets against the final
        # runtime num_envs (CLI --num_envs overrides cfg.scene.num_envs after __post_init__).
        # At most 1 nut/bolt pair contacts the 2 elastomer pads per env, so auto-sizing for all
        # spawned nuts/bolts simultaneously overlapping over-allocates by an order of magnitude.
        coll_cfg = getattr(self.cfg.sim.physics, "collision_cfg", None)
        if coll_cfg is not None:
            n_envs = max(1, int(self.cfg.scene.num_envs))
            if coll_cfg.rigid_contact_max is None:
                nconmax = max(600, int(getattr(self.cfg.sim.physics.solver_cfg, "nconmax", 600) or 600))
                coll_cfg.rigid_contact_max = max(4 * nconmax * n_envs, 65_536)
            if coll_cfg.max_triangle_pairs is None:
                coll_cfg.max_triangle_pairs = min(max(1_000_000, 24_576 * n_envs), 1 << 26)
        with newton_builder_world_hook(self._make_world_builder_hook()):
            super()._init_sim(render_mode, **kwargs)

    def _setup_scene(self) -> None:
        self.robot: Articulation = self.scene["robot"]
        self.nuts: list[RigidObject] = [self.scene[f"nut_{s.name.lower()}"] for s in self._specs]
        self.bolts: list[RigidObject] = [self.scene[f"bolt_{s.name.lower()}"] for s in self._specs]
        if self.cfg.enable_tactile_obs and self.cfg.hydroelastic_contact:
            thumb_cfg, index_cfg = make_tactile_sensor_cfgs(
                reference_search_m=self.cfg.tactile_reference_search_m,
                pool_size=self.cfg.tactile_pool_size,
            )
            for s_cfg in (thumb_cfg, index_cfg):
                s_cfg.prim_path = s_cfg.prim_path.format(ENV_REGEX_NS=self.scene.env_regex_ns)
                s_cfg.filter_shape_prim_expr = [
                    expr.format(ENV_REGEX_NS=self.scene.env_regex_ns) for expr in s_cfg.filter_shape_prim_expr
                ]
            self.tactile_thumb: TactileSensor | None = TactileSensor(thumb_cfg)
            self.tactile_index: TactileSensor | None = TactileSensor(index_cfg)
            self.scene.sensors["tactile_thumb"] = self.tactile_thumb
            self.scene.sensors["tactile_index"] = self.tactile_index
        else:
            self.tactile_thumb = None
            self.tactile_index = None

    def _configure_gym_env_spaces(self) -> None:
        super()._configure_gym_env_spaces()
        if self.cfg.enable_tactile_obs:
            stack = max(1, int(self.cfg.obs_stack))
            map_h = MAP_SIZE // self.cfg.tactile_pool_size
            map_w = MAP_SIZE // self.cfg.tactile_pool_size
            self.single_observation_space["tactile"] = gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(2 * stack, map_h, map_w),
                dtype=np.float32,
            )

    # -----------------------------------------------------------------------
    # Task tensors & static geometry lookup tables
    # -----------------------------------------------------------------------

    def _init_task_buffers(self) -> None:
        n, k = self.num_envs, self._num_nuts
        dev = self.device

        def _t(vals, dtype=torch.float32) -> torch.Tensor:
            return torch.tensor(vals, dtype=dtype, device=dev)

        def _z(*shape: int, dtype=torch.float32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=dev)

        def _eye_quat(*lead: int) -> torch.Tensor:
            q = torch.zeros((*lead, 4), dtype=torch.float32, device=dev)
            q[..., 3] = 1.0
            return q

        # Resolve robot joint and body indices.
        name_to_jidx = {name: i for i, name in enumerate(self.robot.joint_names)}
        self._active_joint_ids = _t([name_to_jidx[nm] for nm in ACTIVE_JOINT_NAMES], torch.long)
        self._arm_joint_ids = self._active_joint_ids[:7]
        self._curled_joint_ids = _t([name_to_jidx[nm] for nm in CURLED_FINGERS_RAD if nm in name_to_jidx], torch.long)
        self._curled_joint_vals = _t([val for nm, val in CURLED_FINGERS_RAD.items() if nm in name_to_jidx])

        body_to_idx = {name: i for i, name in enumerate(self.robot.body_names)}
        self._palm_body_idx = body_to_idx["right_hand_C_MC"]
        self._thumb_body_idx = body_to_idx["right_thumb_elastomer"]
        self._index_body_idx = body_to_idx["right_index_elastomer"]

        # Joint limits for clamping targets.
        limits = self.robot.data.joint_pos_limits.torch[0]  # (num_joints, 2)
        self._joint_lo, self._joint_hi = limits[:, 0].clone(), limits[:, 1].clone()
        self._active_lo = self._joint_lo[self._active_joint_ids]
        self._active_hi = self._joint_hi[self._active_joint_ids]

        # Per-size IK base poses, arm translation Jacobian pseudoinverses, and slew budget.
        self._base_q_active = _t(np.stack([sol.q_active_rad for sol in self._pinch_solutions], axis=0))  # (K, 16)
        self._arm_jac_pinv = _t(np.stack([sol.arm_pos_jac_pinv for sol in self._pinch_solutions], axis=0))  # (K, 7, 3)
        self._thumb_local_pt = _t(self._pinch_solutions[0].thumb_local_pt)
        self._index_local_pt = _t(self._pinch_solutions[0].index_local_pt)
        self._step_delta = (
            torch.cat(
                (
                    torch.full((7,), self.cfg.arm_joint_slew_rate_rad_s, dtype=torch.float32, device=dev),
                    torch.full((9,), self.cfg.joint_slew_rate_rad_s, dtype=torch.float32, device=dev),
                )
            )
            * self.step_dt
        )

        # Per-size metric thread specifications on GPU.
        spec_fields = (
            ("_major_diam_m", "major_diameter_m"),
            ("_pitch_m", "pitch_m"),
            ("_across_flats_m", "across_flats_m"),
            ("_outer_radius_m", "outer_radius_m"),
            ("_nut_height_m", "nut_height_m"),
            ("_bolt_height_m", "bolt_height_m"),
            ("_flange_height_m", "flange_height_m"),
            ("_nut_symmetry", "symmetry_order"),
        )
        for attr, field_name in spec_fields:
            setattr(self, attr, _t([float(getattr(s, field_name)) for s in self._specs]))

        style_order = ("hex", "square", "wing")
        self._style_onehot = _z(k, 3)
        for idx, spec in enumerate(self._specs):
            self._style_onehot[idx, style_order.index(spec.style)] = 1.0
        self._hex_indices = _t([i for i, s in enumerate(self._specs) if s.style == "hex"], torch.long)
        self._non_hex_indices = _t([i for i, s in enumerate(self._specs) if s.style != "hex"], torch.long)

        # Blind-reset Z bounds & mean bolt tip height across configured nut variants.
        g_flange = _t([s.flange_height_m for s in self._specs])
        g_bolt = _t([s.bolt_height_m for s in self._specs])
        g_nut = _t([s.nut_height_m for s in self._specs])
        self._mean_bolt_tip_offset = float((g_flange + g_bolt).mean().item())
        self._mean_tip_nut_z_offset = float((g_flange + g_bolt + 0.5 * g_nut).mean().item())
        self._blind_z_min_offset = float((g_flange + 0.5 * g_nut).max().item())
        self._blind_z_max_offset = float((g_flange + g_bolt + 0.5 * g_nut).max().item())

        # Per-contact hydroelastic stiffness must always be active under hydroelastic contact.
        if self.cfg.hydroelastic_contact:
            contacts = self.sim.backend_manager.backend.contacts
            if (
                contacts is None
                or not contacts.per_contact_shape_properties
                or contacts.rigid_contact_stiffness is None
            ):
                raise RuntimeError(
                    "Hydroelastic contact requires Newton per-contact stiffness "
                    "(contacts.per_contact_shape_properties=True and rigid_contact_stiffness allocated)."
                )

        # Tactile pooled cell centres and areas for 7-moment patch summaries.
        if self.cfg.enable_tactile_obs:
            layouts = load_taxel_layouts()
            th_cells, self._thumb_cell_area_m2 = pooled_pad_cell_geometry(layouts, "thumb", self.cfg.tactile_pool_size)
            ix_cells, self._index_cell_area_m2 = pooled_pad_cell_geometry(layouts, "finger", self.cfg.tactile_pool_size)
            self._thumb_cell_pts, self._index_cell_pts = _t(th_cells), _t(ix_cells)
            if not self.cfg.hydroelastic_contact:
                self._init_raycast_tactile(layouts)

        # Runtime episode state & DR buffers.
        self._env_arange = torch.arange(n, dtype=torch.long, device=dev)
        self.active_nut_idx = _z(n, dtype=torch.long)
        self._prev_active_nut_idx = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._parked_initialized = _z(n, dtype=torch.bool)
        self._last_nonfinite = _z(n, dtype=torch.bool)
        self.bolt_pos, self.bolt_tip_pos = _z(n, k, 3), _z(n, k, 3)
        self.bolt_pos_bias, self.coarse_vision_bias = _z(n, 3), _z(n, 3)

        self.env_grip_friction = torch.full((n,), float(self.cfg.pad_mu), dtype=torch.float32, device=dev)
        self.env_bolt_friction = torch.full((n,), 0.4, dtype=torch.float32, device=dev)
        self.env_screw_torque_nm = _z(n)
        self._nut_spin_dofs: torch.Tensor | None = None
        self._dof_frictionloss: torch.Tensor | None = None
        self._init_domain_randomization()

        self.nut_pos, self.nut_lin_vel, self.nut_ang_vel = _z(n, k, 3), _z(n, k, 3), _z(n, k, 3)
        self.nut_rot = _eye_quat(n, k)
        self.nut_prev_rot = self.nut_rot.clone()

        self.nut_engaged = _z(n, k, dtype=torch.bool)
        self.nut_screwed = _z(n, k, dtype=torch.bool)
        self.nut_axial_depth_m, self.nut_radial_dist_m = _z(n, k), _z(n, k)
        self.nut_depth_baseline_m = torch.full((n, k), -1.0, dtype=torch.float32, device=dev)
        self.nut_yaw_turns, self.nut_screw_turns = _z(n, k), _z(n, k)
        self.nut_screw_turns_best, self.nut_screw_turns_gain = _z(n, k), _z(n, k)

        self.palm_pos, self.thumb_pad_pos, self.index_pad_pos, self.pinch_centre_pos = (
            _z(n, 3),
            _z(n, 3),
            _z(n, 3),
            _z(n, 3),
        )
        self.palm_rot, self.thumb_pad_rot, self.index_pad_rot = _eye_quat(n), _eye_quat(n), _eye_quat(n)
        self.thumb_nut_dist, self.index_nut_dist = _z(n), _z(n)
        self.screw_gate = torch.ones(n, dtype=torch.float32, device=dev)

        self._joint_pos_target = self.robot.data.default_joint_pos.torch.clone()
        self._prev_joint_pos_target = self._joint_pos_target.clone()
        self._apply_substep = 0
        self._filtered_actions = _z(n, len(ACTIVE_JOINT_NAMES))

        # Frame-stacking history buffers (filled cleanly on reset before first observation).
        self._obs_stack = max(1, int(self.cfg.obs_stack))
        self._obs_hist_needs_init = torch.ones(n, dtype=torch.bool, device=dev)
        self._single_policy_dim = self.cfg.observation_space // self._obs_stack
        self._policy_obs_hist = _z(n, self._obs_stack, self._single_policy_dim)
        if self.cfg.enable_tactile_obs:
            map_hw = MAP_SIZE // self.cfg.tactile_pool_size
            self._tactile_obs_hist = _z(n, self._obs_stack, 2, map_hw, map_hw)
            self._last_tactile_depth_m = _z(n, 2, map_hw, map_hw)
        else:
            self._tactile_obs_hist = None
            self._last_tactile_depth_m = None
        if self.cfg.state_space > 0:
            self._single_critic_dim = self.cfg.state_space // self._obs_stack
            self._critic_obs_hist = _z(n, self._obs_stack, self._single_critic_dim)
        else:
            self._critic_obs_hist = None
        self._current_tilt_max_deg = min(float(self.cfg.reset_tilt_start_deg), float(self.cfg.reset_tilt_max_deg))
        self._current_non_hex_frac = 0.0
        self._current_torque_scale = 0.0

    # -----------------------------------------------------------------------
    # Curriculum progress, Domain Randomization & Point-Contact Raycast Maps
    # -----------------------------------------------------------------------

    def _global_env_steps(self) -> float:
        """Total environment steps across all DDP ranks for multi-GPU curriculum schedules."""
        world_size = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = int(torch.distributed.get_world_size())
        return float(self.common_step_counter * self.num_envs * world_size)

    def _window_frac(self, window: tuple[float, float] | None) -> float:
        if window is None:
            return 1.0
        lo, hi = float(window[0]), float(window[1])
        if hi <= lo:
            return 1.0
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
                if not (0 <= w < self.num_envs):
                    continue
                for col, frag in enumerate(fragments):
                    if frag in lbl:
                        table[w][col] = s_idx
                        break
            return torch.tensor(table, dtype=torch.int32, device=self.device)

        self._dr_pad_shapes = _bind_table(("/thumb_pad", "/index_pad"))
        self._dr_nut_shapes = _bind_table([f"/{nut_prim_name(s.name)}/" for s in self._specs])
        self._dr_bolt_shapes = _bind_table([f"/{bolt_prim_name(s.name)}/" for s in self._specs])

        # Bind direct MuJoCo-Warp geom_friction indices so per-episode friction DR updates
        # MuJoCo in place on GPU without triggering full-model notify_model_changed(SHAPE_PROPERTIES).
        self._direct_geom_friction = False
        self._mjw_geom_friction: torch.Tensor | None = None
        self._dr_pad_geoms: torch.Tensor | None = None
        self._dr_nut_geoms: torch.Tensor | None = None
        self._dr_bolt_geoms: torch.Tensor | None = None
        solver = getattr(self.sim.backend_manager.backend, "solver", None)
        mjw_model = getattr(solver, "mjw_model", None)
        mjc_to_newton = getattr(solver, "mjc_geom_to_newton_shape", None)
        if mjw_model is not None and mjc_to_newton is not None and hasattr(mjw_model, "geom_friction"):
            gf_torch = wp.to_torch(mjw_model.geom_friction)
            if gf_torch.shape[0] >= self.num_envs:
                m2n_np = mjc_to_newton.numpy()
                world_maps = [
                    {int(s_id): g_id for g_id, s_id in enumerate(m2n_np[w]) if s_id >= 0} for w in range(self.num_envs)
                ]

                def _shapes_to_geoms(shape_tbl: torch.Tensor) -> torch.Tensor:
                    s_np = shape_tbl.cpu().numpy()
                    g_np = np.full_like(s_np, -1)
                    for w in range(self.num_envs):
                        wmap = world_maps[w]
                        for c in range(s_np.shape[1]):
                            g_np[w, c] = wmap.get(int(s_np[w, c]), -1)
                    return torch.tensor(g_np, dtype=torch.long, device=self.device)

                pad_g = _shapes_to_geoms(self._dr_pad_shapes)
                nut_g = _shapes_to_geoms(self._dr_nut_shapes)
                bolt_g = _shapes_to_geoms(self._dr_bolt_shapes)
                if bool((pad_g >= 0).all() and (nut_g >= 0).all() and (bolt_g >= 0).all()):
                    self._mjw_geom_friction = gf_torch
                    self._dr_pad_geoms = pad_g
                    self._dr_nut_geoms = nut_g
                    self._dr_bolt_geoms = bolt_g
                    self._direct_geom_friction = True

    def _init_raycast_tactile(self, layouts: dict[str, np.ndarray]) -> None:
        """Upload taxel geometry to GPU for Warp raycast penetration maps (point-contact tactile)."""
        pool = int(self.cfg.tactile_pool_size)
        map_w = MAP_SIZE // pool
        pad_pts = []
        pad_inw = []
        pad_cells = []
        max_t = 0
        for key in ("thumb", "finger"):
            pts = np.asarray(layouts[f"{key}_points"], dtype=np.float32)
            nrm = np.asarray(layouts[f"{key}_normals"], dtype=np.float32)
            mask = np.asarray(layouts[f"{key}_mask"], dtype=bool)
            rows, cols = np.nonzero(mask)
            cell_ids = (rows // pool) * map_w + (cols // pool)
            pad_pts.append(pts)
            pad_inw.append(-nrm)  # inward into elastomer pad
            pad_cells.append(cell_ids.astype(np.int32))
            max_t = max(max_t, len(pts))

        pts_arr = np.zeros((2, max_t, 3), dtype=np.float32)
        inw_arr = np.zeros((2, max_t, 3), dtype=np.float32)
        cell_arr = np.full((2, max_t), -1, dtype=np.int32)
        for p in range(2):
            cnt = len(pad_pts[p])
            pts_arr[p, :cnt] = pad_pts[p]
            inw_arr[p, :cnt] = pad_inw[p]
            cell_arr[p, :cnt] = pad_cells[p]

        wp_dev = wp.device_from_torch(self.device)
        self._rc_taxel_pts = wp.array(pts_arr, dtype=wp.vec3, device=wp_dev)
        self._rc_taxel_inw = wp.array(inw_arr, dtype=wp.vec3, device=wp_dev)
        self._rc_taxel_cell = wp.array(cell_arr, dtype=wp.int32, device=wp_dev)
        self._rc_num_taxels = max_t
        self._rc_out_buf = torch.zeros((self.num_envs, 2, map_w * map_w), dtype=torch.float32, device=self.device)

    def _eval_raycast_tactile_depth_m(self) -> torch.Tensor:
        """Evaluate point-contact raycast penetration depth ``(N, 2, H, W)`` [m] against active nuts."""
        backend = self.sim.backend_manager.backend
        model = backend.model
        state = backend.state_0
        body_pos_w = self.robot.data.body_pos_w.torch
        body_quat_w = self.robot.data.body_quat_w.torch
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
        map_h = MAP_SIZE // self.cfg.tactile_pool_size
        return self._rc_out_buf.view(self.num_envs, 2, map_h, map_h)

    def _bind_thread_friction(self) -> None:
        """Bind each nut free joint's axial spin DOF in MuJoCo for implicit Coulomb thread resistance."""
        backend = self.sim.backend_manager.backend
        solver = backend.solver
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
        stiff_solref = torch.tensor([2.0 * substep_dt, 1.0], dtype=torch.float32, device=self.device)
        stiff_solimp = torch.tensor([0.9999, 0.9999, 0.001, 0.5, 2.0], dtype=torch.float32, device=self.device)
        newton_dofs = wp.to_torch(solver.mjc_dof_to_newton_dof).long()[:, self._nut_spin_dofs]
        if hasattr(model, "mujoco"):
            if hasattr(model.mujoco, "solreffriction"):
                wp.to_torch(model.mujoco.solreffriction)[newton_dofs.reshape(-1)] = stiff_solref
            if hasattr(model.mujoco, "solimpfriction"):
                wp.to_torch(model.mujoco.solimpfriction)[newton_dofs.reshape(-1)] = stiff_solimp
        wp.to_torch(solver.mjw_model.dof_solref)[:, self._nut_spin_dofs] = stiff_solref
        wp.to_torch(solver.mjw_model.dof_solimp)[:, self._nut_spin_dofs] = stiff_solimp
        self._dof_frictionloss = wp.to_torch(solver.mjw_model.dof_frictionloss)

    def _apply_thread_friction(self) -> None:
        """Apply episode thread resistance torque as MuJoCo ``frictionloss`` on engaged active nuts."""
        if self._nut_spin_dofs is None:
            self._bind_thread_friction()
        slots = torch.arange(self._num_nuts, device=self.device)
        active_engaged = self.nut_engaged & (slots.unsqueeze(0) == self.active_nut_idx.unsqueeze(-1))
        torque = torch.where(active_engaged, self.env_screw_torque_nm.unsqueeze(-1), 0.0)
        self._dof_frictionloss[: self.num_envs, self._nut_spin_dofs] = torque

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
        if getattr(model, "shape_material_mu_torsional", None) is not None:
            wp.to_torch(model.shape_material_mu_torsional)[prim_s] = mu_tors
        if getattr(model, "shape_material_mu_rolling", None) is not None:
            wp.to_torch(model.shape_material_mu_rolling)[prim_s] = mu_roll
        if not self._direct_geom_friction:
            return True
        gf = self._mjw_geom_friction
        env_col = env_ids.unsqueeze(-1)
        if slide_only_geoms is not None:
            slide_g = slide_only_geoms[env_ids]
            gf[env_col, slide_g, 0] = mu_col.expand_as(slide_g)
        prim_g = primary_geoms[env_ids]
        gf[env_col, prim_g, 0] = mu_col.expand_as(prim_g)
        gf[env_col, prim_g, 1] = mu_tors
        gf[env_col, prim_g, 2] = mu_roll
        return False

    def _reset_domain_randomization(self, env_ids: torch.Tensor) -> None:
        """Sample per-episode friction DR and curriculum-ramped thread resistance torque."""
        m = int(env_ids.numel())
        if m == 0:
            return
        cfg = self.cfg
        dev = self.device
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
                env_ids,
                mu_bolt,
                primary_shapes=self._dr_bolt_shapes,
                primary_geoms=self._dr_bolt_geoms,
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
            r_flat = 0.5 * self._across_flats_m[act]
            tau_cap = 2.0 * self.env_grip_friction[env_ids] * float(cfg.screw_max_pinch_force_n) * r_flat
            self.env_screw_torque_nm[env_ids] = torch.minimum(tau_raw, tau_cap)
        else:
            self._current_torque_scale = 0.0
            self.env_screw_torque_nm[env_ids] = 0.0

    # -----------------------------------------------------------------------
    # Action handling (delta joint targets with EMA & slew-rate limit)
    # -----------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_joint_pos_target.copy_(self._joint_pos_target)
        self._apply_substep = 0
        raw_actions = actions.clamp(-1.0, 1.0)
        alpha = float(self.cfg.action_ema_alpha)
        self._filtered_actions.mul_(1.0 - alpha).add_(raw_actions, alpha=alpha)
        # Store the EMA-smoothed action so proprioception observes the command sent to the slew-rate limiter.
        self.actions = self._filtered_actions.clone()

        delta_q = self._filtered_actions * self._step_delta
        cur_active_target = self._joint_pos_target[:, self._active_joint_ids]
        next_active_target = (cur_active_target + delta_q).clamp(self._active_lo, self._active_hi)
        self._joint_pos_target[:, self._active_joint_ids] = next_active_target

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

    # -----------------------------------------------------------------------
    # Intermediate kinematics & thread-turn tracking
    # -----------------------------------------------------------------------

    def _refresh_task_state(self, *, advance_turns: bool = False) -> None:
        origins = self.scene.env_origins
        body_pos_w = self.robot.data.body_pos_w.torch
        body_quat_w = self.robot.data.body_quat_w.torch

        self.palm_pos = body_pos_w[:, self._palm_body_idx] - origins
        self.palm_rot = body_quat_w[:, self._palm_body_idx]

        th_body_pos = body_pos_w[:, self._thumb_body_idx] - origins
        th_body_rot = body_quat_w[:, self._thumb_body_idx]
        ix_body_pos = body_pos_w[:, self._index_body_idx] - origins
        ix_body_rot = body_quat_w[:, self._index_body_idx]

        self.thumb_pad_pos = th_body_pos + quat_apply(th_body_rot, self._thumb_local_pt.expand_as(th_body_pos))
        self.thumb_pad_rot = th_body_rot
        self.index_pad_pos = ix_body_pos + quat_apply(ix_body_rot, self._index_local_pt.expand_as(ix_body_pos))
        self.index_pad_rot = ix_body_rot
        self.pinch_centre_pos = 0.5 * (self.thumb_pad_pos + self.index_pad_pos)

        for idx, nut in enumerate(self.nuts):
            self.nut_pos[:, idx] = nut.data.root_pos_w.torch - origins
            self.nut_rot[:, idx] = nut.data.root_quat_w.torch
            self.nut_lin_vel[:, idx] = nut.data.root_lin_vel_w.torch
            self.nut_ang_vel[:, idx] = nut.data.root_ang_vel_w.torch

        engaged, axial_depth, radial_dist = nut_engaged_on_bolt(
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
        self.nut_engaged = engaged
        self.nut_axial_depth_m = axial_depth
        self.nut_radial_dist_m = radial_dist

        if advance_turns:
            baseline, turns, turns_best, turns_gain, prev_rot, yaw_turns = advance_screw_turns(
                engaged,
                axial_depth,
                self._pitch_m,
                self.nut_depth_baseline_m,
                self.nut_screw_turns,
                self.nut_screw_turns_best,
                self.nut_rot,
                self.nut_prev_rot,
                self.nut_yaw_turns,
            )
            # Re-baseline while the nut finishes settling under gravity after reset so initial
            # drop jitter never pays free screw reward.
            if self.cfg.reset_settle_steps > 0:
                settling = (self.episode_length_buf < self.cfg.reset_settle_steps).unsqueeze(-1)
                settled_base = torch.where(engaged, axial_depth, torch.full_like(axial_depth, -1.0))
                baseline = torch.where(settling, settled_base, baseline)
                turns = torch.where(settling, torch.zeros_like(turns), turns)
                turns_best = torch.where(settling, torch.zeros_like(turns_best), turns_best)
                turns_gain = torch.where(settling, torch.zeros_like(turns_gain), turns_gain)
                yaw_turns = torch.where(settling, torch.zeros_like(yaw_turns), yaw_turns)
                prev_rot = torch.where(settling.unsqueeze(-1), self.nut_rot, prev_rot)

            self.nut_depth_baseline_m = baseline
            self.nut_screw_turns = turns
            self.nut_screw_turns_best = turns_best
            self.nut_screw_turns_gain = turns_gain
            self.nut_prev_rot = prev_rot
            self.nut_yaw_turns = yaw_turns
            self.nut_screwed = self.nut_screwed | (engaged & (turns >= self.cfg.target_screw_turns))

        active_nut_p = self.nut_pos[self._env_arange, self.active_nut_idx]
        self.thumb_nut_dist = torch.linalg.vector_norm(self.thumb_pad_pos - active_nut_p, dim=-1)
        self.index_nut_dist = torch.linalg.vector_norm(self.index_pad_pos - active_nut_p, dim=-1)
        screw_dist = torch.maximum(self.thumb_nut_dist, self.index_nut_dist)
        self.screw_gate = grip_tanh_gate(screw_dist, self.cfg.screw_gate_inflection_m, self.cfg.screw_gate_sigma_m)

    # -----------------------------------------------------------------------
    # Observations, rewards, terminations, resets
    # -----------------------------------------------------------------------

    @staticmethod
    def _apply_bounded_noise(pos: torch.Tensor, bias: torch.Tensor, max_err: float) -> torch.Tensor:
        """Add per-episode bias + 20% step jitter clamped to a Euclidean ball of radius ``max_err``."""
        if max_err <= 0.0:
            return pos
        noise = bias + 0.2 * max_err * torch.randn_like(pos)
        scale = (max_err / torch.linalg.vector_norm(noise, dim=-1, keepdim=True).clamp(min=1.0e-8)).clamp(max=1.0)
        return pos + noise * scale

    def _seen_bolt_tip_pos(self) -> torch.Tensor:
        """Noisy bolt tip position for the non-privileged actor (mean tip Z hides nut size)."""
        bolt_tip = self.bolt_tip_pos[self._env_arange, self.active_nut_idx].clone()
        if self._num_nuts > 1:
            bolt_tip[:, 2] = self.bolt_pos[self._env_arange, self.active_nut_idx, 2] + self._mean_bolt_tip_offset
        return self._apply_bounded_noise(bolt_tip, self.bolt_pos_bias, float(self.cfg.bolt_pos_noise_m))

    def _seen_nut_pos(self) -> torch.Tensor:
        """Noisy active nut position for vision/tactile actors (10 mm episode bias + step jitter, no orientation)."""
        nut_p = self.nut_pos[self._env_arange, self.active_nut_idx]
        return self._apply_bounded_noise(nut_p, self.coarse_vision_bias, float(self.cfg.coarse_vision_max_error_m))

    def _relative_target_obs(self, target_pos: torch.Tensor) -> torch.Tensor:
        """Pack world position, palm-frame vector, fingertip vectors, and fingertip distances (14 dims)."""
        in_palm = quat_apply_inverse(self.palm_rot, target_pos - self.palm_pos)
        th_rel = self.thumb_pad_pos - target_pos
        ix_rel = self.index_pad_pos - target_pos
        return torch.cat(
            (
                target_pos,
                in_palm,
                th_rel,
                ix_rel,
                torch.linalg.vector_norm(th_rel, dim=-1, keepdim=True),
                torch.linalg.vector_norm(ix_rel, dim=-1, keepdim=True),
            ),
            dim=-1,
        )

    def _build_privileged_state(self) -> torch.Tensor:
        act = self.active_nut_idx
        ea = self._env_arange
        nut_p = self.nut_pos[ea, act]
        nut_q = self.nut_rot[ea, act]
        nut_lv = self.nut_lin_vel[ea, act]
        nut_av = self.nut_ang_vel[ea, act]
        bolt_tip = self.bolt_tip_pos[ea, act]

        nut_in_palm = quat_apply_inverse(self.palm_rot, nut_p - self.palm_pos)
        th_to_nut = self.thumb_pad_pos - nut_p
        ix_to_nut = self.index_pad_pos - nut_p

        qx, qy, qz, qw = nut_q[:, 0], nut_q[:, 1], nut_q[:, 2], nut_q[:, 3]
        level_cos = (1.0 - 2.0 * (qx * qx + qy * qy)).abs().clamp(0.0, 1.0 - 1.0e-7)
        tilt_rad = torch.acos(level_cos)
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        across = self.thumb_pad_pos[:, :2] - self.index_pad_pos[:, :2]
        phase = self._nut_symmetry[act] * (yaw - torch.atan2(across[:, 1], across[:, 0]))

        screw_ang_vel = -nut_av[:, 2]
        turns_best = self.nut_screw_turns_best[ea, act]
        turns_to_go = (self.cfg.target_screw_turns - turns_best).clamp(min=0.0)
        time_left = 1.0 - self.episode_length_buf.float() / float(max(1, self.max_episode_length))

        progress = torch.stack(
            (
                self.nut_engaged[ea, act].float(),
                self.nut_axial_depth_m[ea, act],
                self.nut_depth_baseline_m[ea, act],
                self.nut_radial_dist_m[ea, act],
                level_cos,
                self.nut_yaw_turns[ea, act],
                screw_ang_vel,
                self.nut_screw_turns[ea, act],
                turns_best,
                turns_to_go,
                self.nut_screwed[ea, act].float(),
                self.screw_gate,
                time_left,
            ),
            dim=-1,
        )
        one_hot = torch.nn.functional.one_hot(act, num_classes=self._num_nuts).float()

        return torch.cat(
            (
                nut_p,
                nut_q,
                nut_lv,
                nut_av,
                nut_in_palm,
                th_to_nut,
                ix_to_nut,
                self.thumb_nut_dist.unsqueeze(-1),
                self.index_nut_dist.unsqueeze(-1),
                bolt_tip - nut_p,
                progress,
                tilt_rad.unsqueeze(-1),
                torch.sin(phase).unsqueeze(-1),
                torch.cos(phase).unsqueeze(-1),
                self._outer_radius_m[act].unsqueeze(-1),
                self._style_onehot[act],
                self.env_grip_friction.unsqueeze(-1),
                self.env_bolt_friction.unsqueeze(-1),
                self.env_screw_torque_nm.unsqueeze(-1),
                self.bolt_pos_bias,
                self.coarse_vision_bias,
                one_hot,
            ),
            dim=-1,
        )

    def _push_obs_history(self, hist: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """Roll per-env frame stack by one step, filling all slots on freshly reset envs."""
        if self._obs_stack == 1:
            return frame
        needs_init = self._obs_hist_needs_init
        if needs_init.all():
            hist.copy_(frame.unsqueeze(1).expand_as(hist))
        else:
            hist[:, :-1].copy_(hist[:, 1:].clone())
            hist[:, -1].copy_(frame)
            if needs_init.any():
                hist[needs_init] = frame[needs_init].unsqueeze(1).expand(-1, self._obs_stack, *frame.shape[1:])
        out = hist.reshape(self.num_envs, -1, *frame.shape[2:]) if frame.ndim >= 3 else hist.reshape(self.num_envs, -1)
        # Return an owned copy so callers (e.g. RSL-RL's transition buffer) are not mutated in-place
        # when the next env.step() rolls the history buffer before storage.add_transitions() copies it.
        return out.clone()

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._refresh_task_state()

        q_pos = self.robot.data.joint_pos.torch[:, self._active_joint_ids]
        q_vel = self.robot.data.joint_vel.torch[:, self._active_joint_ids]
        prop = torch.cat(
            (
                q_pos,
                q_vel,
                self.actions,
                self.palm_pos,
                self.palm_rot,
                self.thumb_pad_pos,
                self.thumb_pad_rot,
                self.index_pad_pos,
                self.index_pad_rot,
                self.pinch_centre_pos,
            ),
            dim=-1,
        )

        seen_bolt = self._seen_bolt_tip_pos()
        bolt_obs = self._relative_target_obs(seen_bolt)
        seen_nut = self._seen_nut_pos()
        coarse_vision_obs = torch.cat((self._relative_target_obs(seen_nut), seen_bolt - seen_nut), dim=-1)
        gt_state = torch.nan_to_num(self._build_privileged_state(), nan=0.0, posinf=10.0, neginf=-10.0)

        tactile_maps: torch.Tensor | None = None
        if self.cfg.enable_tactile_obs:
            # Normalize deformation maps [m] to [0, 1] -> (N, 2, H, W).
            scale = float(self.cfg.tactile_full_scale_m)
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
            self._last_tactile_depth_m.copy_(torch.nan_to_num(depth_maps, nan=0.0, posinf=scale, neginf=0.0))
            tactile_maps = torch.nan_to_num((depth_maps / scale).clamp(0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
            patches = [
                compute_patch_features(
                    tactile_maps[:, pad_idx],
                    cell_pts,
                    cell_area_m2=cell_area,
                    full_scale_m=scale,
                    pad_stiffness_pa_m=self.cfg.pad_kh,
                )
                for pad_idx, (cell_pts, cell_area) in enumerate(
                    (
                        (self._thumb_cell_pts, self._thumb_cell_area_m2),
                        (self._index_cell_pts, self._index_cell_area_m2),
                    )
                )
            ]
            policy_parts = (prop, bolt_obs, coarse_vision_obs, *patches)
        elif self.cfg.enable_privileged_policy_obs:
            policy_parts = (prop, bolt_obs, gt_state)
        else:
            # No-tactile asymmetric actor: proprio + noisy bolt/nut pose, privileged critic.
            policy_parts = (prop, bolt_obs, coarse_vision_obs)

        policy_frame = torch.nan_to_num(torch.cat(policy_parts, dim=-1), nan=0.0, posinf=10.0, neginf=-10.0)
        obs: dict[str, torch.Tensor] = {"policy": self._push_obs_history(self._policy_obs_hist, policy_frame)}
        if tactile_maps is not None:
            obs["tactile"] = self._push_obs_history(self._tactile_obs_hist, tactile_maps)
        if self._critic_obs_hist is not None:
            obs["critic"] = self._push_obs_history(self._critic_obs_hist, gt_state)
        self._obs_hist_needs_init.fill_(False)
        return obs

    def _get_rewards(self) -> torch.Tensor:
        ea = self._env_arange
        act = self.active_nut_idx

        # Primary task reward: tightening turns gained past episode best, gated by fingertip proximity.
        turns_gain = self.nut_screw_turns_gain[ea, act]
        screw_rew = self.cfg.screw_progress_reward_scale * turns_gain * self.screw_gate

        # Dense fingertip stay-on-nut shaping clamped at the hex flat surface so the hand
        # pulls cleanly onto tilted/cross-threaded nuts while screw turns dominate the return.
        flat_radius = 0.5 * self._across_flats_m[act]
        th_surf_dist = (self.thumb_nut_dist - flat_radius).clamp(min=0.0)
        ix_surf_dist = (self.index_nut_dist - flat_radius).clamp(min=0.0)
        reach_prox = 0.5 * (
            (1.0 - torch.tanh(th_surf_dist / self.cfg.reach_distance_sigma_m))
            + (1.0 - torch.tanh(ix_surf_dist / self.cfg.reach_distance_sigma_m))
        )
        reach_rew = self.cfg.reach_reward_scale * reach_prox

        total_rew = screw_rew + reach_rew
        total_rew = torch.nan_to_num(total_rew, nan=0.0, posinf=0.0, neginf=0.0)
        total_rew = torch.where(self._last_nonfinite, torch.zeros_like(total_rew), total_rew)

        # Episode metrics for TensorBoard / logging.
        log = {
            "screw_turns": torch.nan_to_num(self.nut_screw_turns[ea, act], nan=0.0).mean(),
            "screw_turns_best": torch.nan_to_num(self.nut_screw_turns_best[ea, act], nan=0.0).mean(),
            "engaged_frac": self.nut_engaged[ea, act].float().mean(),
            "screw_reward": torch.nan_to_num(screw_rew, nan=0.0).mean(),
            "reach_reward": torch.nan_to_num(reach_rew, nan=0.0).mean(),
            "reset_tilt_max_deg": torch.tensor(self._current_tilt_max_deg, dtype=torch.float32, device=self.device),
            "non_hex_frac": torch.tensor(self._current_non_hex_frac, dtype=torch.float32, device=self.device),
            "screw_torque_mnm": (self.env_screw_torque_nm.mean() * 1.0e3),
            "grip_friction": self.env_grip_friction.mean(),
            "bolt_friction": self.env_bolt_friction.mean(),
        }
        # True episode-final metrics recorded only on completed non-faulted episodes.
        done_valid = self.reset_buf & ~self._last_nonfinite
        if bool(done_valid.any()):
            log["final_screw_turns"] = torch.nan_to_num(self.nut_screw_turns[ea, act][done_valid], nan=0.0).mean()
            log["final_screw_turns_best"] = torch.nan_to_num(
                self.nut_screw_turns_best[ea, act][done_valid], nan=0.0
            ).mean()
            log["final_engaged_frac"] = self.nut_engaged[ea, act][done_valid].float().mean()
        if self.cfg.enable_tactile_obs and self._last_tactile_depth_m is not None:
            th_peak_mm = self._last_tactile_depth_m[:, 0].amax(dim=(-2, -1)).mean() * 1.0e3
            ix_peak_mm = self._last_tactile_depth_m[:, 1].amax(dim=(-2, -1)).mean() * 1.0e3
            log["tactile_thumb_peak_mm"] = torch.nan_to_num(th_peak_mm, nan=0.0)
            log["tactile_index_peak_mm"] = torch.nan_to_num(ix_peak_mm, nan=0.0)
        self.extras["log"] = log
        return total_rew

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_task_state(advance_turns=True)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        ea = self._env_arange
        act = self.active_nut_idx
        active_nut_pos = self.nut_pos[ea, act]
        nonfinite = (
            ~torch.isfinite(active_nut_pos).all(dim=-1)
            | ~torch.isfinite(self.thumb_pad_pos).all(dim=-1)
            | ~torch.isfinite(self.index_pad_pos).all(dim=-1)
        )
        if hasattr(self.sim.backend_manager, "get_non_finite_worlds"):
            solver_faults = wp.to_torch(self.sim.backend_manager.get_non_finite_worlds())
            nonfinite = nonfinite | solver_faults[: self.num_envs]
        self._last_nonfinite = nonfinite
        dropped = active_nut_pos[:, 2] < (self.cfg.bolt_base_pos_e[2] - 0.04)
        too_far = torch.maximum(self.thumb_nut_dist, self.index_nut_dist) > self.cfg.max_tip_nut_distance_m
        terminated = dropped | too_far | nonfinite
        return terminated, time_out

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

        dev = self.device
        origins = self.scene.env_origins[env_ids]
        zero_vel6 = torch.zeros((m, 6), dtype=torch.float32, device=dev)
        ident_quat = torch.zeros((m, 4), dtype=torch.float32, device=dev)
        ident_quat[:, 3] = 1.0

        # Sample one active nut style per episode with the non-hex shape curriculum.
        has_both_styles = self._hex_indices.numel() > 0 and self._non_hex_indices.numel() > 0
        if has_both_styles and self.cfg.non_hex_fraction >= 0.0:
            non_hex_p = float(self.cfg.non_hex_fraction) * self._window_frac(self.cfg.non_hex_ramp_env_steps)
            self._current_non_hex_frac = non_hex_p
            draw_non_hex = torch.rand((m,), dtype=torch.float32, device=dev) < non_hex_p
            hex_pick = self._hex_indices[torch.randint(0, int(self._hex_indices.numel()), (m,), device=dev)]
            non_hex_pick = self._non_hex_indices[torch.randint(0, int(self._non_hex_indices.numel()), (m,), device=dev)]
            act_ids = torch.where(draw_non_hex, non_hex_pick, hex_pick)
        else:
            self._current_non_hex_frac = float(self._non_hex_indices.numel()) / float(max(1, self._num_nuts))
            act_ids = torch.randint(0, self._num_nuts, (m,), dtype=torch.long, device=dev)
        self.active_nut_idx[env_ids] = act_ids

        bx, by, bz = self.cfg.bolt_base_pos_e
        xy_jitter = (2.0 * torch.rand((m, 2), dtype=torch.float32, device=dev) - 1.0) * self.cfg.reset_bolt_xy_jitter_m

        # Sample per-episode bolt tracker bias (5 mm ball) and coarse-vision nut bias (10 mm ball).
        if self.cfg.bolt_pos_noise_m > 0.0:
            self.bolt_pos_bias[env_ids] = _sample_in_ball((m,), self.cfg.bolt_pos_noise_m, dev)
        else:
            self.bolt_pos_bias[env_ids] = 0.0
        if self.cfg.coarse_vision_bias_m > 0.0:
            self.coarse_vision_bias[env_ids] = _sample_in_ball((m,), self.cfg.coarse_vision_bias_m, dev)
        else:
            self.coarse_vision_bias[env_ids] = 0.0

        # Sample per-episode friction DR & curriculum-ramped thread resistance torque.
        self._reset_domain_randomization(env_ids)

        prev_act = self._prev_active_nut_idx[env_ids]
        faults = self._last_nonfinite[env_ids]
        if hasattr(self.sim.backend_manager, "get_non_finite_worlds"):
            faults = faults | wp.to_torch(self.sim.backend_manager.get_non_finite_worlds())[env_ids]
        uninit = (~self._parked_initialized[env_ids]) | faults

        # Place active bolt at jittered XY; park newly deactivated bolts (skip untouched parked slots).
        active_bolt_pos = torch.stack(
            (
                torch.full((m,), bx, dtype=torch.float32, device=dev) + xy_jitter[:, 0],
                torch.full((m,), by, dtype=torch.float32, device=dev) + xy_jitter[:, 1],
                torch.full((m,), bz, dtype=torch.float32, device=dev),
            ),
            dim=-1,
        )
        for idx, bolt in enumerate(self.bolts):
            dirty = uninit | (act_ids == idx) | (prev_act == idx)
            if not bool(dirty.any()):
                continue
            d_env_ids = env_ids[dirty]
            d_m = int(d_env_ids.numel())
            mask = (act_ids[dirty] == idx).unsqueeze(-1)
            parked = torch.tensor((-0.70 - idx * 0.12, -0.60, 0.25), dtype=torch.float32, device=dev).expand(d_m, 3)
            pos_local = torch.where(mask, active_bolt_pos[dirty], parked)
            self.bolt_pos[d_env_ids, idx] = pos_local
            self.bolt_tip_pos[d_env_ids, idx] = pos_local
            self.bolt_tip_pos[d_env_ids, idx, 2] += float(self._flange_height_m[idx] + self._bolt_height_m[idx])
            bolt.write_root_pose_to_sim_index(
                root_pose=torch.cat((pos_local + origins[dirty], ident_quat[:d_m]), dim=-1), env_ids=d_env_ids
            )
            bolt.write_root_velocity_to_sim_index(root_velocity=zero_vel6[:d_m], env_ids=d_env_ids)

        # Place active nut on bolt tip with random yaw and cross-thread tilt about the
        # horizontal thumb->index pinch axis (keeps opposing nut faces aligned with the pads).
        zeros = torch.zeros(m, dtype=torch.float32, device=dev)
        yaw = (2.0 * torch.rand(m, dtype=torch.float32, device=dev) - 1.0) * math.pi
        tilt_hi_deg = float(self.cfg.reset_tilt_max_deg)
        tilt_lo_deg = min(float(self.cfg.reset_tilt_start_deg), tilt_hi_deg)
        if self.cfg.tilt_curriculum_steps > 0:
            progress = min(1.0, self._global_env_steps() / float(self.cfg.tilt_curriculum_steps))
        else:
            progress = 1.0
        self._current_tilt_max_deg = tilt_lo_deg + progress * (tilt_hi_deg - tilt_lo_deg)
        tilt_max = math.radians(self._current_tilt_max_deg)
        tilt_sign = torch.where(torch.rand(m, dtype=torch.float32, device=dev) < 0.5, -1.0, 1.0)
        tilt = tilt_sign * (torch.rand(m, dtype=torch.float32, device=dev) * tilt_max)
        # Unit horizontal pinch axis u (matched to pinch_ik.py) and perpendicular lateral axis.
        pinch_u = torch.tensor((0.9765, -0.2155, 0.0), dtype=torch.float32, device=dev)
        pinch_u = pinch_u / torch.linalg.vector_norm(pinch_u)
        u_batch = pinch_u.unsqueeze(0).expand(m, 3)
        side = torch.tensor((float(pinch_u[1]), float(-pinch_u[0]), 0.0), dtype=torch.float32, device=dev).unsqueeze(0)
        tilt_axis = (
            torch.cos(tilt).unsqueeze(-1) * torch.tensor((0.0, 0.0, 1.0), device=dev)
            + torch.sin(tilt).unsqueeze(-1) * side
        )
        low_side = side * tilt_sign.unsqueeze(-1)
        nut_quat = quat_mul(quat_from_angle_axis(tilt, u_batch), quat_from_euler_xyz(zeros, zeros, yaw))
        ins_m = float(self.cfg.cross_thread_insertion_m)
        lat_m = float(self.cfg.cross_thread_lateral_m)

        for idx, nut in enumerate(self.nuts):
            dirty = uninit | (act_ids == idx) | (prev_act == idx) | (nut.data.root_pos_w.torch[env_ids, 2] < -5.0)
            if not bool(dirty.any()):
                continue
            d_env_ids = env_ids[dirty]
            d_m = int(d_env_ids.numel())
            mask = (act_ids[dirty] == idx).unsqueeze(-1)
            tip_z = bz + float(self._flange_height_m[idx] + self._bolt_height_m[idx])
            tip_pos = torch.stack(
                (active_bolt_pos[dirty, 0], active_bolt_pos[dirty, 1], torch.full((d_m,), tip_z, device=dev)), dim=-1
            )
            nut_half_h = 0.5 * float(self._nut_height_m[idx])
            active_nut_pos = tip_pos + tilt_axis[dirty] * (nut_half_h - ins_m) + lat_m * low_side[dirty]
            parked_nut_pos = torch.tensor((-0.70 - idx * 0.12, -0.60, 0.05), dtype=torch.float32, device=dev).expand(
                d_m, 3
            )
            pos_local = torch.where(mask, active_nut_pos, parked_nut_pos)
            quat = torch.where(mask, nut_quat[dirty], ident_quat[:d_m])
            self.nut_pos[d_env_ids, idx] = pos_local
            self.nut_rot[d_env_ids, idx] = quat
            self.nut_lin_vel[d_env_ids, idx] = 0.0
            self.nut_ang_vel[d_env_ids, idx] = 0.0
            nut.write_root_pose_to_sim_index(
                root_pose=torch.cat((pos_local + origins[dirty], quat), dim=-1), env_ids=d_env_ids
            )
            nut.write_root_velocity_to_sim_index(root_velocity=zero_vel6[:d_m], env_ids=d_env_ids)

        self._prev_active_nut_idx[env_ids] = act_ids
        self._parked_initialized[env_ids] = True
        self._last_nonfinite[env_ids] = False

        # Adapt arm joints instantaneously on GPU via damped Jacobian pseudoinverse.
        # Reset posture depends ONLY on the noisy bolt XY and noisy nut Z (with a fixed worst-case
        # wide aperture) so zero privileged nut info leaks into step-0 proprioception.
        z_pinch = (self._mean_tip_nut_z_offset + self.coarse_vision_bias[env_ids, 2]).clamp(
            self._blind_z_min_offset, self._blind_z_max_offset
        )
        delta_xyz = torch.stack(
            (
                xy_jitter[:, 0] + self.bolt_pos_bias[env_ids, 0],
                xy_jitter[:, 1] + self.bolt_pos_bias[env_ids, 1],
                z_pinch - self._mean_tip_nut_z_offset,
            ),
            dim=-1,
        )
        q_full = self.robot.data.default_joint_pos.torch[env_ids].clone()
        q_active = self._base_q_active[act_ids].clone()
        delta_arm = torch.bmm(self._arm_jac_pinv[act_ids], delta_xyz.unsqueeze(-1)).squeeze(-1)
        q_active[:, :7] = q_active[:, :7] + delta_arm
        q_active = q_active.clamp(self._active_lo, self._active_hi)
        q_full[:, self._active_joint_ids] = q_active
        q_full[:, self._curled_joint_ids] = self._curled_joint_vals

        zero_jvel = torch.zeros_like(q_full)
        self.robot.write_joint_position_to_sim_index(position=q_full, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=zero_jvel, env_ids=env_ids)
        self._joint_pos_target[env_ids] = q_full
        self._prev_joint_pos_target[env_ids] = q_full
        self.robot.actuators.target_command.set_position_index(value=q_full, env_ids=env_ids)

        # Reset action filters and thread-progress accumulators.
        self._filtered_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.nut_depth_baseline_m[env_ids] = -1.0
        self.nut_prev_rot[env_ids] = self.nut_rot[env_ids]
        self.nut_yaw_turns[env_ids] = 0.0
        self.nut_screw_turns[env_ids] = 0.0
        self.nut_screw_turns_best[env_ids] = 0.0
        self.nut_screw_turns_gain[env_ids] = 0.0
        self.nut_screwed[env_ids] = False
        self._obs_hist_needs_init[env_ids] = True

        if self.tactile_thumb is not None:
            self.tactile_thumb.reset(env_ids=env_ids)
        if self.tactile_index is not None:
            self.tactile_index.reset(env_ids=env_ids)
