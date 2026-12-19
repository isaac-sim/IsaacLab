# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Direct RL environment for hydroelastic tactile nut threading."""

from __future__ import annotations

import math
from collections.abc import Sequence

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sensors import HydroelasticPadSpec, TactileSensor, make_hydroelastic_pad_hook

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_angle_axis,
    quat_from_euler_xyz,
    quat_mul,
    scale_transform,
)

from isaaclab_assets import load_flexiv_rizon4s_sharpa_wave_assets

from .geometry import get_metric_spec, grip_tanh_gate, parked_fastener_pos
from .nut_threading_env_cfg import (
    PAD_SOLIMP,
    SHARPA_PAD_PRIORITY,
    SHARPA_PAD_SOLREF,
    TACTILE_MAP_SIZE,
    NutThreadingEnvCfg,
    make_tactile_sensor_cfgs,
)
from .pinch_ik import solve_batched_pinch_ik, solve_pinch_on_bolt_pose
from .randomization import DomainRandomizer, ramp_progress
from .robot_cfg import ACTIVE_JOINT_NAMES, CURLED_FINGERS_RAD, FINGERTIP_PAD_CONTACT_POINTS_M
from .tactile import TactileFeatureExtractor
from .thread_state import ActiveThreadState


def _sample_in_ball(shape: tuple[int, ...], radius: float, device: torch.device | str) -> torch.Tensor:
    """Sample uniformly inside a 3D Euclidean ball of radius ``radius``."""
    v = torch.randn((*shape, 3), dtype=torch.float32, device=device)
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=1.0e-8)
    r = torch.rand((*shape, 1), dtype=torch.float32, device=device).pow(1.0 / 3.0) * float(radius)
    return v * (r / norm)


class NutThreadingEnv(DirectRLEnv):
    """Hydroelastic tactile nut threading on Flexiv Rizon 4s + Sharpa Wave with Newton hydroelastic pads."""

    cfg: NutThreadingEnvCfg

    def __init__(self, cfg: NutThreadingEnvCfg, render_mode: str | None = None, **kwargs) -> None:
        cfg.sync_derived_fields()
        self._specs = tuple(get_metric_spec(s) for s in cfg.nut_sizes)
        self._num_nuts = len(self._specs)

        self._assets = load_flexiv_rizon4s_sharpa_wave_assets()
        self._base_q_active_np: np.ndarray | None = solve_pinch_on_bolt_pose(
            bolt_base_xyz=cfg.reset.bolt_base_pos_e,
            nut_specs=self._specs,
            pinch_clearance_m=cfg.reset.pinch_clearance_m,
            start_depth_m=cfg.reset.ik_seed_depth_m,
            bolt_pos_noise_m=cfg.vision_noise.bolt_pos_noise_m,
            usd_path=str(self._assets.usd_path),
        )

        super().__init__(cfg, render_mode, **kwargs)

        self.robot: Articulation = self.scene["robot"]
        self.nuts: list[RigidObject] = [self.scene[f"nut_{s.name.lower()}"] for s in self._specs]
        self.bolts: list[RigidObject] = [self.scene[f"bolt_{s.name.lower()}"] for s in self._specs]
        self.tactile_thumb: TactileSensor | None = self.scene.sensors.get("tactile_thumb")
        self.tactile_index: TactileSensor | None = self.scene.sensors.get("tactile_index")
        self._init_task_buffers()

    # ------------------------------------------------------------------
    # Scene setup & hydroelastic pad attachment
    # ------------------------------------------------------------------

    def _init_sim(self, render_mode: str | None = None, **kwargs) -> None:
        # Resolve the public robot USD lazily at startup so config import needs no asset cache or network.
        if not self.cfg.scene.robot.spawn.usd_path:
            self.cfg.scene.robot.spawn.usd_path = str(self._assets.usd_path)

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
        if self.cfg.tactile.enable and self.cfg.contact.hydroelastic:
            thumb_cfg, index_cfg = make_tactile_sensor_cfgs(
                assets=self._assets,
                reference_search_m=self.cfg.tactile.reference_search_m,
                pool_size=self.cfg.tactile.pool_size,
            )
            for name, sensor_cfg in (("tactile_thumb", thumb_cfg), ("tactile_index", index_cfg)):
                if not hasattr(self.cfg.scene, name):
                    setattr(self.cfg.scene, name, sensor_cfg)
                    transient_sensors.append(name)

        pad_hook = make_hydroelastic_pad_hook(
            [
                HydroelasticPadSpec(
                    body_suffix=body_suffix,
                    mesh_path=mesh_path,
                    sdf_path=sdf_path,
                    shape_name=shape_name,
                    kh=float(self.cfg.contact.pad_kh),
                    gap=float(self.cfg.contact.pad_contact_gap),
                    mu=float(self.cfg.contact.pad_mu),
                    is_hydroelastic=bool(self.cfg.contact.hydroelastic),
                    disable_shape_substring="elastomer_HB1",
                    solref=SHARPA_PAD_SOLREF,
                    solref_mode=1,
                    solimp=PAD_SOLIMP,
                    priority=SHARPA_PAD_PRIORITY,
                )
                for body_suffix, shape_name, mesh_path, sdf_path in (
                    (
                        "right_thumb_elastomer",
                        "thumb_pad",
                        self._assets.thumb_mesh_path,
                        self._assets.thumb_sdf_path,
                    ),
                    (
                        "right_index_elastomer",
                        "index_pad",
                        self._assets.finger_mesh_path,
                        self._assets.finger_sdf_path,
                    ),
                )
            ]
        )
        try:
            with newton_builder_world_hook(pad_hook):
                super()._init_sim(render_mode, **kwargs)
        finally:
            for name in transient_sensors:
                if hasattr(self.cfg.scene, name):
                    delattr(self.cfg.scene, name)

    def _configure_gym_env_spaces(self) -> None:
        super()._configure_gym_env_spaces()
        if self.cfg.tactile.enable:
            stack = max(1, int(self.cfg.obs_stack))
            map_hw = TACTILE_MAP_SIZE // self.cfg.tactile.pool_size
            self.single_observation_space["tactile"] = gym.spaces.Box(
                low=0.0, high=1.0, shape=(2 * stack, map_hw, map_hw), dtype=np.float32
            )

    # ------------------------------------------------------------------
    # Task buffers & helper components
    # ------------------------------------------------------------------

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
        self._active_lo, self._active_hi = limits[act_ids, 0].clone(), limits[act_ids, 1].clone()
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
        slew = [self.cfg.action.arm_slew_rate_rad_s] * 7 + [self.cfg.action.finger_slew_rate_rad_s] * 9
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

        if self.cfg.contact.hydroelastic:
            c = self.sim.backend_manager.backend.contacts
            if c is None or not c.per_contact_shape_properties or c.rigid_contact_stiffness is None:
                raise RuntimeError("Hydroelastic contact requires Newton per-contact stiffness buffers.")

        self.tactile_features: TactileFeatureExtractor | None = (
            TactileFeatureExtractor(
                n,
                pool_size=self.cfg.tactile.pool_size,
                pad_kh=self.cfg.contact.pad_kh,
                reference_search_m=self.cfg.tactile.reference_search_m,
                use_raycast=not self.cfg.contact.hydroelastic,
                device=dev,
                assets=self._assets,
            )
            if self.cfg.tactile.enable
            else None
        )

        # Runtime episode state, DR manager, active-nut thread tracker & action filters.
        self._env_arange = torch.arange(n, dtype=torch.long, device=dev)
        self._z_axis = _t((0.0, 0.0, 1.0))
        self._parked_bolt_pos = _t([parked_fastener_pos(i, is_nut=False) for i in range(k)])
        self._parked_nut_pos = _t([parked_fastener_pos(i, is_nut=True) for i in range(k)])
        self.active_nut_idx = _z(n, dtype=torch.long)
        self._prev_active_nut_idx = torch.full((n,), -1, dtype=torch.long, device=dev)
        self._parked_initialized, self._last_nonfinite = _z(n, dtype=torch.bool), _z(n, dtype=torch.bool)
        self.active_bolt_pos, self.active_bolt_tip_pos = _z(n, 3), _z(n, 3)
        self.bolt_pos_bias, self.coarse_vision_bias, self.reset_tilt_rad = _z(n, 3), _z(n, 3), _z(n)

        self.randomization = DomainRandomizer(
            sim=self.sim,
            num_envs=n,
            specs=self._specs,
            rand_cfg=self.cfg.randomization,
            curr_cfg=self.cfg.curriculum,
            pad_mu=self.cfg.contact.pad_mu,
            major_diam_m=self._major_diam_m,
            across_flats_m=self._across_flats_m,
            nut_height_m=self._nut_height_m,
            device=dev,
        )
        self.thread_state = ActiveThreadState(n, dev)

        self.active_nut_pos, self.active_nut_lin_vel, self.active_nut_ang_vel = _z(n, 3), _z(n, 3), _z(n, 3)
        self.active_nut_rot = _eye_quat(n)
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
        if self.cfg.tactile.enable:
            map_hw = TACTILE_MAP_SIZE // self.cfg.tactile.pool_size
            self._tactile_obs_hist: torch.Tensor | None = _z(n, self._obs_stack, 2, map_hw, map_hw)
        else:
            self._tactile_obs_hist = None
        self._critic_obs_hist = (
            _z(n, self._obs_stack, self.cfg.state_space // self._obs_stack) if self.cfg.state_space > 0 else None
        )

    def _global_env_steps(self) -> float:
        world_size = (
            int(torch.distributed.get_world_size())
            if (torch.distributed.is_available() and torch.distributed.is_initialized())
            else 1
        )
        return float(self.common_step_counter * self.num_envs * world_size)

    # ------------------------------------------------------------------
    # Action handling (delta joint targets with EMA & slew-rate limit)
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_joint_pos_target.copy_(self._joint_pos_target)
        self._apply_substep = 0
        alpha = float(self.cfg.action.ema_alpha)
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
        if self._apply_substep == 1:
            self.randomization.apply_thread_friction(
                active_nut_idx=self.active_nut_idx,
                active_engaged=self.thread_state.engaged,
                sim_dt=float(self.cfg.sim.dt),
                num_substeps=int(self.cfg.sim.physics.num_substeps),
            )

    # ------------------------------------------------------------------
    # Kinematics & active-nut thread-turn tracking
    # ------------------------------------------------------------------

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

        ea, act = self._env_arange, self.active_nut_idx
        if self._num_nuts == 1:
            nut0 = self.nuts[0].data
            self.active_nut_pos = nut0.root_pos_w.torch - origins
            self.active_nut_rot = nut0.root_quat_w.torch
            self.active_nut_lin_vel = nut0.root_lin_vel_w.torch
            self.active_nut_ang_vel = nut0.root_ang_vel_w.torch
        else:
            self.active_nut_pos = (
                torch.stack([nut.data.root_pos_w.torch for nut in self.nuts], dim=1)[ea, act] - origins
            )
            self.active_nut_rot = torch.stack([nut.data.root_quat_w.torch for nut in self.nuts], dim=1)[ea, act]
            self.active_nut_lin_vel = torch.stack([nut.data.root_lin_vel_w.torch for nut in self.nuts], dim=1)[ea, act]
            self.active_nut_ang_vel = torch.stack([nut.data.root_ang_vel_w.torch for nut in self.nuts], dim=1)[ea, act]

        self.thread_state.update(
            nut_pos=self.active_nut_pos,
            nut_rot=self.active_nut_rot,
            bolt_pos=self.active_bolt_pos,
            major_diameter_m=self._major_diam_m[act],
            pitch_m=self._pitch_m[act],
            bolt_height_m=self._bolt_height_m[act],
            flange_height_m=self._flange_height_m[act],
            nut_height_m=self._nut_height_m[act],
            radial_tolerance_m=self.cfg.reward.engage_radial_tolerance_m,
            max_tilt_rad=self.cfg.reward.engage_max_tilt_rad,
            target_screw_turns=self.cfg.reward.target_screw_turns,
            advance_turns=advance_turns,
        )

        self.thumb_nut_dist = torch.linalg.vector_norm(self.thumb_pad_pos - self.active_nut_pos, dim=-1)
        self.index_nut_dist = torch.linalg.vector_norm(self.index_pad_pos - self.active_nut_pos, dim=-1)
        self.screw_gate = grip_tanh_gate(
            torch.maximum(self.thumb_nut_dist, self.index_nut_dist),
            self.cfg.reward.screw_gate_inflection_m,
            self.cfg.reward.screw_gate_sigma_m,
        )

    # ------------------------------------------------------------------
    # Observations, rewards, terminations, resets
    # ------------------------------------------------------------------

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
        bolt_tip = self.active_bolt_tip_pos.clone()
        if self._num_nuts > 1:
            bolt_tip[:, 2] = self.active_bolt_pos[:, 2] + self._mean_bolt_tip_offset
        return self._apply_bounded_noise(bolt_tip, self.bolt_pos_bias, float(self.cfg.vision_noise.bolt_pos_noise_m))

    def _seen_nut_pos(self) -> torch.Tensor:
        return self._apply_bounded_noise(
            self.active_nut_pos,
            self.coarse_vision_bias,
            float(self.cfg.vision_noise.coarse_max_error_m),
            jitter_std=float(self.cfg.vision_noise.coarse_jitter_m),
        )

    def _relative_target_obs(self, target_pos: torch.Tensor) -> torch.Tensor:
        """Pack env-local pos, palm-frame vector, env-local fingertip vectors, and fingertip distances (14 dims)."""
        th_rel, ix_rel = self.thumb_pad_pos - target_pos, self.index_pad_pos - target_pos
        palm_rel = quat_apply_inverse(self.palm_rot, target_pos - self.palm_pos)
        th_d = torch.linalg.vector_norm(th_rel, dim=-1, keepdim=True)
        ix_d = torch.linalg.vector_norm(ix_rel, dim=-1, keepdim=True)
        return torch.cat((target_pos, palm_rel, th_rel, ix_rel, th_d, ix_d), dim=-1)

    def _build_privileged_state(self) -> torch.Tensor:
        act, ts, dr = self.active_nut_idx, self.thread_state, self.randomization
        nut_p, nut_q = self.active_nut_pos, self.active_nut_rot
        nut_lv, nut_av, bolt_tip = self.active_nut_lin_vel, self.active_nut_ang_vel, self.active_bolt_tip_pos

        palm_q_conj, nut_q_conj = quat_conjugate(self.palm_rot), quat_conjugate(nut_q)
        th_to_nut, ix_to_nut = self.thumb_pad_pos - nut_p, self.index_pad_pos - nut_p
        th_to_bolt, ix_to_bolt = self.thumb_pad_pos - bolt_tip, self.index_pad_pos - bolt_tip

        qx, qy, qz, qw = nut_q[:, 0], nut_q[:, 1], nut_q[:, 2], nut_q[:, 3]
        level_cos = (1.0 - 2.0 * (qx * qx + qy * qy)).abs().clamp(0.0, 1.0 - 1.0e-7)
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        across = self.thumb_pad_pos[:, :2] - self.index_pad_pos[:, :2]
        phase = self._nut_symmetry[act] * (yaw - torch.atan2(across[:, 1], across[:, 0]))

        scalars = torch.stack(
            (
                ts.engaged.float(),
                ts.axial_depth_m,
                ts.depth_baseline_m,
                ts.radial_dist_m,
                level_cos,
                ts.yaw_turns,
                -nut_av[:, 2],
                ts.turns,
                ts.turns_best,
                (self.cfg.reward.target_screw_turns - ts.turns_best).clamp(min=0.0),
                ts.screwed.float(),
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
        dr_scalars = torch.stack((dr.grip_friction, dr.bolt_friction, dr.screw_torque_nm), dim=-1)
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

    def _read_tactile_depth_maps_m(self) -> torch.Tensor:
        if self.cfg.contact.hydroelastic:
            return torch.stack(
                (
                    self.tactile_thumb.data.deformation_map.torch[:, 0],
                    self.tactile_index.data.deformation_map.torch[:, 0],
                ),
                dim=1,
            )
        body_pos_w, body_quat_w = self.robot.data.body_pos_w.torch, self.robot.data.body_quat_w.torch
        pad_pos = torch.stack((body_pos_w[:, self._thumb_body_idx], body_pos_w[:, self._index_body_idx]), dim=1)
        pad_quat = torch.stack((body_quat_w[:, self._thumb_body_idx], body_quat_w[:, self._index_body_idx]), dim=1)
        active_shapes = self.randomization.nut_shapes[self._env_arange, self.active_nut_idx]
        return self.tactile_features.eval_raycast_depth_m(
            backend=self.sim.backend_manager.backend,
            pad_pos_w=pad_pos,
            pad_quat_w=pad_quat,
            active_nut_shapes=active_shapes,
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._refresh_task_state()
        q_pos = self.robot.data.joint_pos.torch[:, self._active_joint_ids]
        q_vel = self.robot.data.joint_vel.torch[:, self._active_joint_ids]
        q_err = self._joint_pos_target[:, self._active_joint_ids] - q_pos
        prop = torch.cat(
            (
                scale_transform(q_pos, self._active_lo, self._active_hi),
                scale_transform(q_vel, -self._active_vel_lim, self._active_vel_lim),
                q_err,
                self.actions,
                self.palm_pos,
                self.palm_rot,
                self.thumb_pad_pos,
                self.index_pad_pos,
                self.thumb_pad_rot,
                self.index_pad_rot,
                self.pinch_centre_pos,
            ),
            dim=-1,
        )

        seen_bolt = self._seen_bolt_tip_pos()
        bolt_obs = self._relative_target_obs(seen_bolt)
        gt_state = torch.nan_to_num(self._build_privileged_state(), nan=0.0, posinf=10.0, neginf=-10.0)

        tactile_maps: torch.Tensor | None = None
        if self.cfg.enable_privileged_policy_obs and not self.cfg.tactile.enable:
            policy_parts: tuple[torch.Tensor, ...] = (prop, bolt_obs, gt_state)
        else:
            seen_nut = self._seen_nut_pos()
            ix_gate, th_gate = (
                grip_tanh_gate(
                    torch.linalg.vector_norm(pad - seen_nut, dim=-1),
                    self.cfg.reward.screw_gate_inflection_m,
                    self.cfg.reward.screw_gate_sigma_m,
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
            if self.tactile_features is not None:
                tactile_maps, patches = self.tactile_features.encode_and_summarize(self._read_tactile_depth_maps_m())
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
        act, ts, dr, rew_cfg = self.active_nut_idx, self.thread_state, self.randomization, self.cfg.reward
        screw_rew = rew_cfg.screw_progress_scale * ts.turns_gain * self.screw_gate

        flat_radius = 0.5 * self._across_flats_m[act]
        th_d = (self.thumb_nut_dist - flat_radius).clamp(min=0.0)
        ix_d = (self.index_nut_dist - flat_radius).clamp(min=0.0)
        sig = rew_cfg.reach_distance_sigma_m
        reach_rew = rew_cfg.reach_scale * (1.0 - 0.5 * (torch.tanh(th_d / sig) + torch.tanh(ix_d / sig)))

        total_rew = torch.nan_to_num(screw_rew + reach_rew, nan=0.0, posinf=0.0, neginf=0.0)
        total_rew = torch.where(self._last_nonfinite, torch.zeros_like(total_rew), total_rew)

        turns = torch.nan_to_num(ts.turns, nan=0.0)
        turns_best = torch.nan_to_num(ts.turns_best, nan=0.0)
        engaged = ts.engaged
        log = {
            "screw_turns": turns.mean(),
            "screw_turns_best": turns_best.mean(),
            "engaged_frac": engaged.float().mean(),
            "screw_reward": torch.nan_to_num(screw_rew, nan=0.0).mean(),
            "reach_reward": torch.nan_to_num(reach_rew, nan=0.0).mean(),
            "reset_tilt_max_deg": torch.tensor(dr.current_tilt_max_deg, dtype=torch.float32, device=self.device),
            "non_hex_frac": torch.tensor(dr.current_non_hex_frac, dtype=torch.float32, device=self.device),
            "screw_torque_mnm": dr.screw_torque_nm.mean() * 1.0e3,
            "grip_friction": dr.grip_friction.mean(),
            "bolt_friction": dr.bolt_friction.mean(),
        }
        done_valid = self.reset_buf & ~self._last_nonfinite
        if bool(done_valid.any()):
            log["final_screw_turns"] = turns[done_valid].mean()
            log["final_screw_turns_best"] = turns_best[done_valid].mean()
            log["final_engaged_frac"] = engaged[done_valid].float().mean()
        if self.tactile_features is not None:
            for i, name in enumerate(("tactile_thumb_peak_mm", "tactile_index_peak_mm")):
                log[name] = torch.nan_to_num(
                    self.tactile_features.last_depth_m[:, i].amax(dim=(-2, -1)).mean() * 1.0e3, nan=0.0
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
        nonfinite = (
            ~torch.isfinite(self.active_nut_pos).all(dim=-1)
            | ~torch.isfinite(self.thumb_pad_pos).all(dim=-1)
            | ~torch.isfinite(self.index_pad_pos).all(dim=-1)
            | wp.to_torch(self.sim.backend_manager.get_non_finite_worlds())[: self.num_envs]
        )
        self._last_nonfinite = nonfinite
        tx, ty, _ = self.cfg.scene.table.init_state.pos
        hx, hy = 0.5 * self.cfg.scene.table.spawn.size[0], 0.5 * self.cfg.scene.table.spawn.size[1]
        off_table = (
            (self.active_nut_pos[:, 0] < tx - hx)
            | (self.active_nut_pos[:, 0] > tx + hx)
            | (self.active_nut_pos[:, 1] < ty - hy)
            | (self.active_nut_pos[:, 1] > ty + hy)
            | (self.active_nut_pos[:, 2] < self.cfg.reset.bolt_base_pos_e[2] - 0.04)
        )
        return off_table | (self.index_nut_dist > self.cfg.reward.max_tip_nut_distance_m) | nonfinite, time_out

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
        rst, noise_cfg, curr = self.cfg.reset, self.cfg.vision_noise, self.cfg.curriculum
        global_steps = self._global_env_steps()
        zero_vel6 = torch.zeros((m, 6), dtype=torch.float32, device=dev)
        ident_quat = torch.zeros((m, 4), dtype=torch.float32, device=dev)
        ident_quat[:, 3] = 1.0

        # Sample one active nut style per episode with the non-hex shape curriculum.
        if self._hex_indices.numel() > 0 and self._non_hex_indices.numel() > 0 and curr.non_hex_fraction >= 0.0:
            non_hex_p = float(curr.non_hex_fraction) * ramp_progress(global_steps, curr.non_hex_ramp_env_steps)
            self.randomization.current_non_hex_frac = non_hex_p
            hex_pick = self._hex_indices[torch.randint(0, int(self._hex_indices.numel()), (m,), device=dev)]
            non_hex_pick = self._non_hex_indices[torch.randint(0, int(self._non_hex_indices.numel()), (m,), device=dev)]
            act_ids = torch.where(torch.rand((m,), dtype=torch.float32, device=dev) < non_hex_p, non_hex_pick, hex_pick)
        else:
            self.randomization.current_non_hex_frac = float(self._non_hex_indices.numel()) / float(
                max(1, self._num_nuts)
            )
            act_ids = torch.randint(0, self._num_nuts, (m,), dtype=torch.long, device=dev)
        self.active_nut_idx[env_ids] = act_ids

        bz = rst.bolt_base_pos_e[2]
        xy_jitter = (2.0 * torch.rand((m, 2), dtype=torch.float32, device=dev) - 1.0) * rst.bolt_xy_jitter_m
        self.bolt_pos_bias[env_ids] = (
            _sample_in_ball((m,), noise_cfg.bolt_pos_noise_m, dev) if noise_cfg.bolt_pos_noise_m > 0.0 else 0.0
        )
        self.coarse_vision_bias[env_ids] = (
            _sample_in_ball((m,), noise_cfg.coarse_bias_m, dev) if noise_cfg.coarse_bias_m > 0.0 else 0.0
        )
        self.randomization.reset_episodes(env_ids, self.active_nut_idx, global_steps)

        prev_act = self._prev_active_nut_idx[env_ids]
        faults = self._last_nonfinite[env_ids] | wp.to_torch(self.sim.backend_manager.get_non_finite_worlds())[env_ids]
        uninit = (~self._parked_initialized[env_ids]) | faults

        # Place active bolt at jittered XY; park newly deactivated bolts.
        active_bolt_pos = torch.tensor(rst.bolt_base_pos_e, dtype=torch.float32, device=dev).expand(m, 3).clone()
        active_bolt_pos[:, :2] += xy_jitter
        self.active_bolt_pos[env_ids] = active_bolt_pos
        active_bolt_tip = active_bolt_pos.clone()
        active_bolt_tip[:, 2] += self._flange_height_m[act_ids] + self._bolt_height_m[act_ids]
        self.active_bolt_tip_pos[env_ids] = active_bolt_tip

        for idx, bolt in enumerate(self.bolts):
            dirty = uninit | (act_ids == idx) | (prev_act == idx)
            if not bool(dirty.any()):
                continue
            d_env_ids = env_ids[dirty]
            d_m = int(d_env_ids.numel())
            pos_local = torch.where(
                (act_ids[dirty] == idx).unsqueeze(-1), active_bolt_pos[dirty], self._parked_bolt_pos[idx].expand(d_m, 3)
            )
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
        tilt_hi = float(curr.tilt_max_deg)
        tilt_lo = min(float(curr.tilt_start_deg), tilt_hi)
        self.randomization.current_tilt_max_deg = tilt_lo + ramp_progress(global_steps, curr.tilt_ramp_env_steps) * (
            tilt_hi - tilt_lo
        )
        tilt_sign = torch.where(torch.rand(m, dtype=torch.float32, device=dev) < 0.5, -1.0, 1.0)
        tilt = tilt_sign * (
            torch.rand(m, dtype=torch.float32, device=dev) * math.radians(self.randomization.current_tilt_max_deg)
        )
        self.reset_tilt_rad[env_ids] = tilt.abs()
        tilt_axis = torch.cos(tilt).unsqueeze(-1) * self._z_axis + torch.sin(tilt).unsqueeze(-1) * side
        low_side = side * tilt_sign.unsqueeze(-1)
        nut_quat = quat_mul(quat_from_angle_axis(tilt, u_batch), quat_from_euler_xyz(zeros, zeros, yaw))
        ins_m, lat_m = float(rst.cross_thread_insertion_m), float(rst.cross_thread_lateral_m)

        active_nut_pos_batch = (
            active_bolt_tip + tilt_axis * (0.5 * self._nut_height_m[act_ids] - ins_m).unsqueeze(-1) + lat_m * low_side
        )
        self.active_nut_pos[env_ids] = active_nut_pos_batch
        self.active_nut_rot[env_ids] = nut_quat
        self.active_nut_lin_vel[env_ids] = 0.0
        self.active_nut_ang_vel[env_ids] = 0.0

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
            nut.write_root_pose_to_sim_index(
                root_pose=torch.cat((pos_local + origins[dirty], quat), dim=-1), env_ids=d_env_ids
            )
            nut.write_root_velocity_to_sim_index(root_velocity=zero_vel6[:d_m], env_ids=d_env_ids)

        self._prev_active_nut_idx[env_ids] = act_ids
        self._parked_initialized[env_ids] = True
        self._last_nonfinite[env_ids] = False

        # Blind 2-finger pinch IK: noisy bolt XY, mean tip Z + coarse-vision bias, max outer radius aperture.
        c_lo, c_hi = rst.pinch_clearance_range_m
        clearance = c_lo + torch.rand(m, dtype=torch.float32, device=dev) * (c_hi - c_lo)
        half_aperture = (self._max_outer_radius_m + float(noise_cfg.bolt_pos_noise_m) + clearance).unsqueeze(-1)
        z_pinch = (self._mean_tip_nut_z_offset + self.coarse_vision_bias[env_ids, 2]).clamp(
            self._blind_z_min_offset, self._blind_z_max_offset
        )
        centre_w = active_bolt_pos + origins
        centre_w[:, :2] += self.bolt_pos_bias[env_ids, :2]
        centre_w[:, 2] += z_pinch
        q_full = solve_batched_pinch_ik(
            self.robot,
            env_ids,
            q_full,
            torch.stack((centre_w + half_aperture * u_batch, centre_w - half_aperture * u_batch), dim=1),
            pad_body_ids=self._pinch_pad_body_ids,
            jacobi_body_ids=self._pinch_jacobi_body_ids,
            jac_cols=self._pinch_ik_jac_cols,
            active_joint_ids=self._active_joint_ids,
            active_lo=self._active_lo,
            active_hi=self._active_hi,
            pad_offsets=self._pinch_pad_offsets,
            ik_eye=self._pinch_ik_eye,
        )
        q_full[:, self._curled_joint_ids] = self._curled_joint_vals

        self.robot.write_joint_position_to_sim_index(position=q_full, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_full), env_ids=env_ids)
        self._joint_pos_target[env_ids] = q_full
        self._prev_joint_pos_target[env_ids] = q_full
        self.robot.actuators.target_command.set_position_index(value=q_full, env_ids=env_ids)

        # Reset action filters, active-nut thread progress & observation history (scene.reset handles sensors).
        self._filtered_actions[env_ids], self.actions[env_ids] = 0.0, 0.0
        self.thread_state.reset(env_ids, nut_quat)
        self._obs_hist_needs_init[env_ids] = True
