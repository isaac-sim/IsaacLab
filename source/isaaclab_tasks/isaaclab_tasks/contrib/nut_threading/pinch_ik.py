# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Startup nominal pinch-on-bolt IK and batched GPU reset pinch IK for Flexiv Rizon 4s + Sharpa Wave."""

from __future__ import annotations

import functools
import math

import newton
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from isaaclab.assets import Articulation
from isaaclab.utils.math import quat_apply, skew_symmetric_matrix

from isaaclab_assets import load_flexiv_rizon4s_sharpa_wave_assets

from .geometry import MetricThreadSpec
from .robot_cfg import ACTIVE_JOINT_NAMES, CURLED_FINGERS_RAD, FINGERTIP_PAD_CONTACT_POINTS_M

_PINCH_THUMB_SEED_RAD: tuple[float, ...] = (0.528, 0.300, 0.161, -0.340, 0.022)
_PINCH_INDEX_SEED_RAD: tuple[float, ...] = (0.626, -0.340, 0.451, 0.302)
_RESET_FINGERTIP_IK_ITERS: int = 20
_RESET_FINGERTIP_IK_TOLERANCE_M: float = 0.001


@functools.lru_cache(maxsize=16)
def _solve_pinch_on_bolt_pose_cached(
    usd_path: str,
    bolt_base_xyz: tuple[float, float, float],
    nut_specs: tuple[MetricThreadSpec, ...],
    pinch_clearance_m: float,
    start_depth_m: float,
    bolt_pos_noise_m: float,
) -> np.ndarray:
    th_pt = np.array(FINGERTIP_PAD_CONTACT_POINTS_M["thumb"], dtype=np.float32)
    ix_pt = np.array(FINGERTIP_PAD_CONTACT_POINTS_M["index"], dtype=np.float32)

    builder = newton.ModelBuilder()
    builder.add_usd(usd_path, floating=False)
    model = builder.finalize(device="cpu")
    state = model.state()

    body_map = {str(lbl).split("/")[-1]: i for i, lbl in enumerate(builder.body_label)}
    q_starts = model.joint_q_start.numpy()
    q_len = len(model.joint_q.numpy())
    joint_map = {
        str(lbl).split("/")[-1]: int(q_starts[i])
        for i, lbl in enumerate(builder.joint_label)
        if "/" in str(lbl) and int(q_starts[i]) < q_len
    }

    opt_idx = [joint_map[name] for name in ACTIVE_JOINT_NAMES]
    lo = model.joint_limit_lower.numpy()[opt_idx].astype(np.float64)
    hi = model.joint_limit_upper.numpy()[opt_idx].astype(np.float64)
    lo_b, hi_b = lo + 0.05, hi - 0.05

    q_template = model.joint_q.numpy().copy()
    for name, val in CURLED_FINGERS_RAD.items():
        q_template[joint_map[name]] = val

    th_bid, ix_bid = body_map["right_thumb_elastomer"], body_map["right_index_elastomer"]
    palm_bid, elbow_bid = body_map["right_hand_C_MC"], body_map["link4"]

    def _eval_fk(q_opt: np.ndarray) -> tuple[np.ndarray, np.ndarray, Rotation, np.ndarray]:
        q = q_template.copy()
        q[opt_idx] = q_opt
        state.joint_q.assign(q.astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        bq = state.body_q.numpy()
        th_tf, ix_tf, pm_tf = bq[th_bid], bq[ix_bid], bq[palm_bid]
        p_th = th_tf[:3] + Rotation.from_quat(th_tf[3:]).apply(th_pt)
        p_ix = ix_tf[:3] + Rotation.from_quat(ix_tf[3:]).apply(ix_pt)
        return p_th.copy(), p_ix.copy(), Rotation.from_quat(pm_tf[3:]), bq[elbow_bid, :3].copy()

    q_pinch_hand = np.array(_PINCH_THUMB_SEED_RAD + _PINCH_INDEX_SEED_RAD, dtype=np.float64)
    q_seed = np.clip(
        np.concatenate([np.radians([0.0, -45.0, 0.0, 110.0, 0.0, 180.0, 90.0]), q_pinch_hand]), lo_b + 1e-3, hi_b - 1e-3
    )
    arm_mid, arm_half_rng = 0.5 * (lo[:7] + hi[:7]), 0.5 * (hi[:7] - lo[:7])

    pinch_dir = np.array([0.9765, -0.2155, 0.0], dtype=np.float64)
    pinch_dir /= np.linalg.norm(pinch_dir)
    palm_tilt = math.radians(10.0)
    tgt_palm_normal = np.array([-math.sin(palm_tilt), 0.0, -math.cos(palm_tilt)], dtype=np.float64)
    tgt_palm_distal = np.array([math.cos(palm_tilt), 0.0, -math.sin(palm_tilt)], dtype=np.float64)
    tgt_palm_lateral = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    mean_tip_nut_z = float(np.mean([s.bolt_tip_z_offset_m + 0.5 * s.nut_height_m for s in nut_specs]))
    half_span = float(max(s.outer_radius_m for s in nut_specs)) + float(bolt_pos_noise_m) + float(pinch_clearance_m)
    nut_pos = np.array([bolt_base_xyz[0], bolt_base_xyz[1], bolt_base_xyz[2] + mean_tip_nut_z - start_depth_m])
    tgt_th, tgt_ix = nut_pos - half_span * pinch_dir, nut_pos + half_span * pinch_dir

    def _residual(q_opt: np.ndarray, reg: float) -> np.ndarray:
        p_th, p_ix, r_pm, p_elb = _eval_fk(q_opt)
        err = np.concatenate(
            [
                (p_th - tgt_th) * 400.0,
                (p_ix - tgt_ix) * 400.0,
                (r_pm.apply(np.array([1.0, 0.0, 0.0])) - tgt_palm_normal) * 20.0,
                (r_pm.apply(np.array([0.0, 0.0, 1.0])) - tgt_palm_distal) * 20.0,
                (r_pm.apply(np.array([0.0, 1.0, 0.0])) - tgt_palm_lateral) * 15.0,
                [max(0.0, 0.35 - p_elb[2]) * 20.0],
                np.maximum(0.0, np.abs((q_opt[:7] - arm_mid) / arm_half_rng) - 0.50) * 5.0,
                (q_opt[7:] - q_pinch_hand) * (3.0 if reg > 0.0 else 0.8),
            ]
        )
        return np.concatenate([err, (q_opt - q_seed) * reg]) if reg > 0.0 else err

    sol1 = least_squares(lambda q: _residual(q, 0.15), q_seed, bounds=(lo_b, hi_b), diff_step=1e-4)
    sol2 = least_squares(lambda q: _residual(q, 0.0), sol1.x, bounds=(lo_b, hi_b), diff_step=1e-4)
    out = sol2.x.astype(np.float32)
    out.setflags(write=False)
    return out


def solve_pinch_on_bolt_pose(
    bolt_base_xyz: tuple[float, float, float],
    nut_specs: tuple[MetricThreadSpec, ...],
    pinch_clearance_m: float = 0.0015,
    start_depth_m: float = 0.002,
    bolt_pos_noise_m: float = 0.005,
    *,
    usd_path: str | None = None,
) -> np.ndarray:
    """Solve a noise-blind flat-palm pinch-on-bolt posture ``q_active_rad`` ``(16,)`` at startup."""
    resolved_usd = usd_path or str(load_flexiv_rizon4s_sharpa_wave_assets().usd_path)
    return _solve_pinch_on_bolt_pose_cached(
        resolved_usd, bolt_base_xyz, nut_specs, pinch_clearance_m, start_depth_m, bolt_pos_noise_m
    ).copy()


def solve_batched_pinch_ik(
    robot: Articulation,
    env_ids: torch.Tensor,
    q: torch.Tensor,
    targets_w: torch.Tensor,
    *,
    pad_body_ids: torch.Tensor,
    jacobi_body_ids: tuple[int, int],
    jac_cols: torch.Tensor,
    active_joint_ids: torch.Tensor,
    active_lo: torch.Tensor,
    active_hi: torch.Tensor,
    pad_offsets: torch.Tensor,
    ik_eye: torch.Tensor,
) -> torch.Tensor:
    """Damped position IK on arm, thumb, and index for both palmar pad contact points."""
    m = int(env_ids.numel())
    if m == 0:
        return q
    offsets = pad_offsets.unsqueeze(0).expand(m, -1, -1).reshape(m * 2, 3)
    damping_sq, max_step_m = 0.02**2, 0.025
    for _ in range(_RESET_FINGERTIP_IK_ITERS):
        # write_joint_position_to_sim_index invalidates per-env FK; body poses and Jacobians refresh lazily.
        pos = robot.data.body_pos_w.torch[env_ids][:, pad_body_ids]
        quat = robot.data.body_quat_w.torch[env_ids][:, pad_body_ids]
        offset_w = quat_apply(quat.reshape(-1, 4), offsets).view(m, 2, 3)
        error = targets_w - (pos + offset_w)
        err_norm = torch.linalg.vector_norm(error, dim=-1)
        active = (err_norm >= _RESET_FINGERTIP_IK_TOLERANCE_M).unsqueeze(-1)
        jac = robot.data.body_link_jacobian_w.torch[env_ids]
        rows = [
            jac[:, jb][:, :3, jac_cols]
            - torch.bmm(skew_symmetric_matrix(offset_w[:, k_idx]), jac[:, jb][:, 3:, jac_cols])
            for k_idx, jb in enumerate(jacobi_body_ids)
        ]
        j_lin = torch.cat(rows, dim=1)
        clamped = error * (max_step_m / err_norm.clamp(min=1.0e-9)).clamp(max=1.0).unsqueeze(-1)
        err = torch.where(active, clamped, 0.0).reshape(m, 6, 1)
        dq = (j_lin.mT @ torch.linalg.solve(j_lin @ j_lin.mT + damping_sq * ik_eye, err)).squeeze(-1)
        q[:, active_joint_ids] = (q[:, active_joint_ids] + dq).clamp(active_lo, active_hi)
        robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
    return q
