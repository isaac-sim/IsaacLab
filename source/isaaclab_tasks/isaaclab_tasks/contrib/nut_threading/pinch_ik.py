# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Startup pinch-on-bolt IK and tactile taxel geometry for Flexiv Rizon 4s + Sharpa Wave."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

import newton
import newton.utils
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import MetricThreadSpec

ASSET_NAME = "flexiv_rizon4s_sharpa_wave"
MAP_SIZE = 240

ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"joint{k}" for k in range(1, 8))
THUMB_JOINT_NAMES: tuple[str, ...] = (
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
)
INDEX_JOINT_NAMES: tuple[str, ...] = (
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
)
ACTIVE_JOINT_NAMES: tuple[str, ...] = ARM_JOINT_NAMES + THUMB_JOINT_NAMES + INDEX_JOINT_NAMES

# Middle, ring, and pinky fingers folded tightly into the palm so they stay well clear
# of the upright bolt, nut, and tabletop with self-collisions enabled.
CURLED_FINGERS_RAD: dict[str, float] = {
    "right_middle_MCP_FE": math.radians(70.0),
    "right_middle_MCP_AA": 0.0,
    "right_middle_PIP": math.radians(80.0),
    "right_middle_DIP": math.radians(60.0),
    "right_ring_MCP_FE": math.radians(70.0),
    "right_ring_MCP_AA": 0.0,
    "right_ring_PIP": math.radians(80.0),
    "right_ring_DIP": math.radians(60.0),
    "right_pinky_CMC": 0.0,
    "right_pinky_MCP_FE": math.radians(70.0),
    "right_pinky_MCP_AA": 0.0,
    "right_pinky_PIP": math.radians(80.0),
    "right_pinky_DIP": math.radians(60.0),
}

# Fingertip pad contact points in each elastomer body frame [m], high on the rounded palmar tip curve.
FINGERTIP_PAD_CONTACT_POINTS_M: dict[str, tuple[float, float, float]] = {
    "thumb": (0.0, -0.026522, -0.001031),
    "index": (0.0, -0.024598, -0.002202),
}

# Nominal thumb/index pinch IK seed angles [rad].
_PINCH_THUMB_SEED_RAD: tuple[float, ...] = (0.528, 0.300, 0.161, -0.340, 0.022)
_PINCH_INDEX_SEED_RAD: tuple[float, ...] = (0.626, -0.340, 0.451, 0.302)


@functools.lru_cache(maxsize=1)
def get_rizon_sharpa_asset_dir() -> Path:
    """Download (or retrieve from cache) the public Flexiv Rizon 4s + Sharpa Wave Newton asset."""
    return Path(newton.utils.download_asset(ASSET_NAME))


@functools.lru_cache(maxsize=1)
def load_taxel_layouts() -> dict[str, np.ndarray]:
    """Load the pre-baked thumb and index finger taxel coordinates, normals, and 240x240 masks."""
    pads_dir = get_rizon_sharpa_asset_dir() / "pads"
    with np.load(pads_dir / "taxel_layouts.npz") as data:
        return {k: data[k].copy() for k in data.files}


def pooled_pad_cell_geometry(
    layouts: dict[str, np.ndarray],
    key: str,
    pool_size: int,
) -> tuple[np.ndarray, float]:
    """Compute pooled cell centres ``(H_out * W_out, 3)`` and nominal cell area [m^2] in the pad frame.

    Dead cells outside the active taxel mask are placed at the origin so weighted patch moments
    remain finite even at zero indentation.
    """
    mask = layouts[f"{key}_mask"]
    pts = layouts[f"{key}_points"].astype(np.float64)
    grid_pts = np.zeros((MAP_SIZE, MAP_SIZE, 3), dtype=np.float64)
    grid_pts[mask] = pts

    out_h = MAP_SIZE // pool_size
    out_w = MAP_SIZE // pool_size
    blocks_pts = grid_pts.reshape(out_h, pool_size, out_w, pool_size, 3)
    blocks_cnt = mask.reshape(out_h, pool_size, out_w, pool_size).sum(axis=(1, 3))
    cell_centers = np.zeros((out_h, out_w, 3), dtype=np.float32)
    valid = blocks_cnt > 0
    cell_centers[valid] = (blocks_pts.sum(axis=(1, 3))[valid] / blocks_cnt[valid, None]).astype(np.float32)

    # Estimate mean active cell area from adjacent valid neighbours in the pooled grid.
    dx = np.linalg.norm(cell_centers[:, 1:] - cell_centers[:, :-1], axis=-1)
    dy = np.linalg.norm(cell_centers[1:, :] - cell_centers[:-1, :], axis=-1)
    valid_dx = valid[:, 1:] & valid[:, :-1]
    valid_dy = valid[1:, :] & valid[:-1, :]
    mean_dx = float(np.median(dx[valid_dx])) if np.any(valid_dx) else 3.0e-4
    mean_dy = float(np.median(dy[valid_dy])) if np.any(valid_dy) else 3.0e-4
    cell_area_m2 = mean_dx * mean_dy
    return cell_centers.reshape(-1, 3), cell_area_m2


@dataclass(frozen=True)
class PinchPoseSolution:
    """Solved nominal pinch-on-bolt posture and 3D arm translation Jacobian pseudoinverse."""

    q_active_rad: np.ndarray  # (16,) [arm(7), thumb(5), index(4)]
    arm_pos_jac_pinv: np.ndarray  # (7, 3) maps delta_xyz [m] -> delta_q_arm [rad] at fixed wrist orientation
    thumb_local_pt: np.ndarray  # (3,)
    index_local_pt: np.ndarray  # (3,)


@functools.lru_cache(maxsize=16)
def solve_pinch_on_bolt_poses(
    bolt_base_xyz: tuple[float, float, float],
    nut_specs: tuple[MetricThreadSpec, ...],
    pinch_clearance_m: float = 0.0015,
    start_depth_m: float = 0.002,
    bolt_pos_noise_m: float = 0.005,
) -> tuple[PinchPoseSolution, ...]:
    """Solve a collision-free, noise-blind flat-palm pinch-on-bolt posture at startup.

    Aligns the Rizon 4s arm straight ahead along ``+X`` with a level downward-facing Sharpa Wave palm
    (palm normal ``-Z``, fingers pointing along ``+X``, middle/ring/pinky
    curled tightly into the palm). Solves a single shape-independent pose at the mean bolt-tip nut
    height with half-aperture ``max(outer_radius_m) + bolt_pos_noise_m + pinch_clearance_m`` so step-0
    proprioception leaks zero information about the active nut's style, yaw, or true offset.
    Also computes the damped 6-DoF palm Jacobian pseudoinverse's translational columns ``(7, 3)`` so
    per-episode noisy bolt XY/Z offsets adapt on GPU in one batched matrix multiply.
    """
    asset_dir = get_rizon_sharpa_asset_dir()
    th_pt = np.array(FINGERTIP_PAD_CONTACT_POINTS_M["thumb"], dtype=np.float32)
    ix_pt = np.array(FINGERTIP_PAD_CONTACT_POINTS_M["index"], dtype=np.float32)

    builder = newton.ModelBuilder()
    builder.add_usd(str(asset_dir / "usd_structured" / "rizon4s_sharpa_wave.usda"), floating=False)
    model = builder.finalize(device="cpu")
    state = model.state()

    body_map = {str(lbl).split("/")[-1]: i for i, lbl in enumerate(builder.body_label)}
    q_len = len(model.joint_q.numpy())
    joint_map = {
        str(lbl).split("/")[-1]: int(model.joint_q_start.numpy()[i])
        for i, lbl in enumerate(builder.joint_label)
        if "/" in str(lbl) and int(model.joint_q_start.numpy()[i]) < q_len
    }

    opt_idx = [joint_map[name] for name in ACTIVE_JOINT_NAMES]
    lo = model.joint_limit_lower.numpy()[opt_idx].astype(np.float64)
    hi = model.joint_limit_upper.numpy()[opt_idx].astype(np.float64)
    lo_b = lo + 0.05
    hi_b = hi - 0.05

    q_template = model.joint_q.numpy().copy()
    for name, val in CURLED_FINGERS_RAD.items():
        q_template[joint_map[name]] = val

    th_bid = body_map["right_thumb_elastomer"]
    ix_bid = body_map["right_index_elastomer"]
    palm_bid = body_map["right_hand_C_MC"]
    elbow_bid = body_map["link4"]

    def _eval_fk(q_opt: np.ndarray):
        q = q_template.copy()
        q[opt_idx] = q_opt
        state.joint_q.assign(q.astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        bq = state.body_q.numpy()
        th_tf, ix_tf, pm_tf = bq[th_bid], bq[ix_bid], bq[palm_bid]
        r_th = Rotation.from_quat(th_tf[3:])
        r_ix = Rotation.from_quat(ix_tf[3:])
        r_pm = Rotation.from_quat(pm_tf[3:])
        p_th = th_tf[:3] + r_th.apply(th_pt)
        p_ix = ix_tf[:3] + r_ix.apply(ix_pt)
        return p_th.copy(), p_ix.copy(), pm_tf[:3].copy(), r_pm, bq[elbow_bid, :3].copy()

    # Straight-ahead elbow-up arm seed with flat downward-facing palm (+Z_palm -> +X, +X_palm -> -Z)
    # and nominal thumb/index pinch angles.
    q_pinch_hand = np.array(_PINCH_THUMB_SEED_RAD + _PINCH_INDEX_SEED_RAD, dtype=np.float64)
    q_seed = np.zeros(len(opt_idx), dtype=np.float64)
    q_seed[:7] = np.radians([0.0, 35.0, 0.0, 90.0, 0.0, -55.0, 180.0])
    q_seed[7:] = q_pinch_hand
    q_seed = np.clip(q_seed, lo_b + 1e-3, hi_b - 1e-3)

    # Natural horizontal thumb->index pinch direction in the flat-palm world frame (almost pure +X).
    pinch_dir = np.array([0.9765, -0.2155, 0.0], dtype=np.float64)
    pinch_dir /= np.linalg.norm(pinch_dir)
    tgt_palm_normal = np.array([0.0, 0.0, -1.0], dtype=np.float64)  # +X_palm points straight down
    tgt_palm_distal = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # +Z_palm points straight forward
    tgt_palm_lateral = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # +Y_palm points toward thumb (+Y)

    mean_tip_nut_z = float(np.mean([s.bolt_tip_z_offset_m + 0.5 * s.nut_height_m for s in nut_specs]))
    max_outer_r = float(max(s.outer_radius_m for s in nut_specs))
    nut_z = bolt_base_xyz[2] + mean_tip_nut_z - start_depth_m
    half_span = max_outer_r + float(bolt_pos_noise_m) + float(pinch_clearance_m)

    nut_pos = np.array([bolt_base_xyz[0], bolt_base_xyz[1], nut_z], dtype=np.float64)
    tgt_th = nut_pos - half_span * pinch_dir
    tgt_ix = nut_pos + half_span * pinch_dir

    def _residual(q_opt: np.ndarray, reg: float) -> np.ndarray:
        p_th, p_ix, _, r_pm, p_elb = _eval_fk(q_opt)
        pm_norm = r_pm.apply(np.array([1.0, 0.0, 0.0]))
        pm_dist = r_pm.apply(np.array([0.0, 0.0, 1.0]))
        pm_lat = r_pm.apply(np.array([0.0, 1.0, 0.0]))
        elb_z_pen = max(0.0, 0.38 - p_elb[2]) * 20.0
        elb_y_pen = abs(p_elb[1]) * 2.0
        arm_sym = np.array([q_opt[0], q_opt[2], q_opt[4]]) * 1.0
        hand_reg = (q_opt[7:] - q_pinch_hand) * (3.0 if reg > 0.0 else 0.8)
        err = np.concatenate(
            [
                (p_th - tgt_th) * 400.0,
                (p_ix - tgt_ix) * 400.0,
                (pm_norm - tgt_palm_normal) * 25.0,
                (pm_dist - tgt_palm_distal) * 25.0,
                (pm_lat - tgt_palm_lateral) * 15.0,
                [elb_z_pen, elb_y_pen],
                arm_sym,
                hand_reg,
            ]
        )
        return np.concatenate([err, (q_opt - q_seed) * reg]) if reg > 0.0 else err

    sol1 = least_squares(lambda q: _residual(q, 0.15), q_seed, bounds=(lo_b, hi_b), diff_step=1e-4)
    sol2 = least_squares(lambda q: _residual(q, 0.0), sol1.x, bounds=(lo_b, hi_b), diff_step=1e-4)
    q_opt = sol2.x.astype(np.float64)

    # Finite-difference 6-DoF palm Jacobian wrt the 7 arm joints so bolt XY/Z jitter adapts cleanly
    # while holding palm orientation flat and fixed.
    _, _, pm_p0, pm_r0, _ = _eval_fk(q_opt)
    jac = np.zeros((6, 7), dtype=np.float64)
    eps = 1e-4
    for j in range(7):
        q_plus = q_opt.copy()
        q_plus[j] += eps
        _, _, pm_p1, pm_r1, _ = _eval_fk(q_plus)
        jac[:3, j] = (pm_p1 - pm_p0) / eps
        jac[3:, j] = (pm_r1 * pm_r0.inv()).as_rotvec() / eps

    damping = 1e-3
    jac_pinv = jac.T @ np.linalg.inv(jac @ jac.T + damping * np.eye(6))
    solution = PinchPoseSolution(
        q_active_rad=q_opt.astype(np.float32),
        arm_pos_jac_pinv=jac_pinv[:, :3].astype(np.float32),
        thumb_local_pt=th_pt,
        index_local_pt=ix_pt,
    )
    return tuple(solution for _ in nut_specs)
