# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ISO metric threaded nuts and bolts, procedural watertight mesh builders, and thread kinematics.

Provides :data:`METRIC_SPECS` (``M4``-``M16``, plus square ``S`` and wing ``W`` styles), watertight helical-thread
mesh builders (:func:`build_threaded_nut_mesh`, :func:`build_threaded_bolt_mesh`), and batched PyTorch kinematics
(:func:`nut_engaged_on_bolt`, :func:`advance_screw_turns`, :func:`grip_tanh_gate`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from isaaclab.utils.math import quat_conjugate, quat_mul

METRIC_SIZES: tuple[str, ...] = ("M4", "M5", "M6", "M7", "M8", "M9", "M10", "M12", "M14", "M16")
DEFAULT_NUT_SIZES: tuple[str, ...] = ("M6", "M8", "M10", "M6S", "M8S", "M10S", "M6W", "M8W", "M10W")

NUT_STYLE_SUFFIXES: dict[str, str] = {"S": "square", "W": "wing"}
NUT_STYLE_SYMMETRY: dict[str, int] = {"hex": 6, "square": 4, "wing": 2}
WING_TIP_RADIUS_PER_FLATS: float = 1.0
WING_HALF_THICKNESS_PER_FLATS: float = 0.12

BOLT_COLOUR: tuple[float, float, float] = (0.52, 0.56, 0.62)
NUT_STATIC_FRICTION, NUT_DYNAMIC_FRICTION = 0.6, 0.5
BOLT_STATIC_FRICTION, BOLT_DYNAMIC_FRICTION = 0.4, 0.3
TABLE_STATIC_FRICTION, TABLE_DYNAMIC_FRICTION = 0.5, 0.4


@dataclass(frozen=True)
class MetricThreadSpec:
    """Dimensions of an ISO metric coarse nut and matching upright bolt [m, kg]."""

    name: str
    major_diameter_m: float
    pitch_m: float
    across_flats_m: float
    nut_height_m: float
    bolt_height_m: float
    flange_radius_m: float
    flange_height_m: float
    radial_clearance_m: float
    mass_kg: float
    colour: tuple[float, float, float]
    style: str = "hex"

    @property
    def symmetry_order(self) -> int:
        return NUT_STYLE_SYMMETRY[self.style]

    @property
    def across_corners_m(self) -> float:
        if self.style == "square":
            return math.sqrt(2.0) * self.across_flats_m
        if self.style == "wing":
            return 2.0 * WING_TIP_RADIUS_PER_FLATS * self.across_flats_m
        return 2.0 * self.across_flats_m / math.sqrt(3.0)

    @property
    def outer_radius_m(self) -> float:
        return 0.5 * self.across_corners_m

    @property
    def thread_depth_m(self) -> float:
        return 0.54127 * self.pitch_m

    @property
    def bolt_tip_z_offset_m(self) -> float:
        return self.flange_height_m + self.bolt_height_m


# (name, major_diam, pitch, flats, nut_h, bolt_h, flange_r, flange_h, clearance, mass_kg, rgb)
_METRIC_SPEC_ROWS: tuple[
    tuple[str, float, float, float, float, float, float, float, float, float, tuple[float, float, float]], ...
] = (
    ("M4", 0.0040, 0.00070, 0.0070, 0.0032, 0.0100, 0.0052, 0.0018, 0.00014, 0.0030, (0.55, 0.82, 0.22)),
    ("M5", 0.0050, 0.00080, 0.0080, 0.0047, 0.0120, 0.0060, 0.0020, 0.00016, 0.0045, (0.20, 0.78, 0.45)),
    ("M6", 0.0060, 0.00100, 0.0100, 0.0052, 0.0140, 0.0075, 0.0022, 0.00020, 0.0060, (0.18, 0.75, 0.78)),
    ("M7", 0.0070, 0.00100, 0.0110, 0.0057, 0.0160, 0.0082, 0.0024, 0.00022, 0.0080, (0.22, 0.52, 0.88)),
    ("M8", 0.0080, 0.00125, 0.0130, 0.0068, 0.0180, 0.0095, 0.0026, 0.00025, 0.0100, (0.45, 0.35, 0.88)),
    ("M9", 0.0090, 0.00125, 0.0145, 0.0075, 0.0200, 0.0105, 0.0028, 0.00028, 0.0125, (0.75, 0.28, 0.82)),
    ("M10", 0.0100, 0.00150, 0.0160, 0.0084, 0.0220, 0.0115, 0.0030, 0.00030, 0.0150, (0.20, 0.72, 0.52)),
    ("M12", 0.0120, 0.00175, 0.0180, 0.0108, 0.0280, 0.0130, 0.0032, 0.00034, 0.0170, (0.85, 0.40, 0.55)),
    ("M14", 0.0140, 0.00200, 0.0210, 0.0128, 0.0320, 0.0150, 0.0034, 0.00038, 0.0190, (0.60, 0.60, 0.20)),
    ("M16", 0.0160, 0.00200, 0.0240, 0.0148, 0.0340, 0.0170, 0.0036, 0.00042, 0.0210, (0.30, 0.45, 0.65)),
)
METRIC_SPECS: dict[str, MetricThreadSpec] = {row[0]: MetricThreadSpec(*row) for row in _METRIC_SPEC_ROWS}


def get_metric_spec(size_name: str) -> MetricThreadSpec:
    """Resolve a size name (e.g. ``"M8"``, ``"M8S"``, ``"M8W"``) to its :class:`MetricThreadSpec`."""
    raw = size_name.strip().upper()
    style = NUT_STYLE_SUFFIXES.get(raw[-1], "hex") if raw else "hex"
    stem = raw[:-1] if style != "hex" else raw
    if stem not in METRIC_SPECS:
        raise ValueError(f"Unknown metric fastener size {size_name!r}; expected one of {METRIC_SIZES}.")
    base = METRIC_SPECS[stem]
    if style == "hex":
        return base
    spec = dataclasses.replace(base, name=raw, style=style)
    thetas = np.linspace(0.0, 2.0 * np.pi, 3600, endpoint=False)
    area_spec = float(0.5 * np.sum(nut_outer_radius_at_angle(spec, thetas) ** 2) * (2.0 * np.pi / 3600))
    area_base = float(0.5 * np.sum(nut_outer_radius_at_angle(base, thetas) ** 2) * (2.0 * np.pi / 3600))
    bore_area = math.pi * (0.5 * base.major_diameter_m) ** 2
    return dataclasses.replace(spec, mass_kg=base.mass_kg * (area_spec - bore_area) / (area_base - bore_area))


def validate_nut_sizes(sizes: Sequence[str]) -> tuple[str, ...]:
    """Validate and canonicalize a non-empty sequence of distinct metric fastener names."""
    if not sizes:
        raise ValueError("nut_sizes must contain at least one metric size.")
    resolved = tuple(get_metric_spec(s).name for s in sizes)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"Duplicate entries in nut_sizes: {resolved}.")
    return resolved


def nut_prim_name(size_name: str) -> str:
    return f"Nut_{get_metric_spec(size_name).name}"


def bolt_prim_name(size_name: str) -> str:
    return f"Bolt_{get_metric_spec(size_name).name}"


def thread_sdf_resolution(
    base_resolution: int, extent_m: float, padding_m: float, pitch_m: float, voxels_per_pitch: float
) -> int:
    """Compute an 8-aligned Newton SDF grid resolution preserving at least ``voxels_per_pitch`` voxels per pitch."""
    needed = math.ceil((extent_m + 2.0 * padding_m) / pitch_m * voxels_per_pitch)
    return int(math.ceil(max(base_resolution, needed) / 8.0) * 8)


# ---------------------------------------------------------------------------
# Watertight 3D helical-thread mesh builders
# ---------------------------------------------------------------------------


def nut_outer_radius_at_angle(spec: MetricThreadSpec, theta: np.ndarray) -> np.ndarray:
    """Outer wall radius of the nut at polar angle ``theta`` in its local frame [m]."""
    theta = np.asarray(theta, dtype=np.float64)
    s = spec.across_flats_m
    if spec.style == "square":
        return (0.5 * s) / np.cos(((theta + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)
    if spec.style == "wing":
        off_axis = np.abs(np.sin(theta))
        with np.errstate(divide="ignore"):
            plate = np.where(off_axis > 0.0, WING_HALF_THICKNESS_PER_FLATS * s / off_axis, np.inf)
        return np.maximum(0.5 * s, np.minimum(plate, WING_TIP_RADIUS_PER_FLATS * s))
    return (0.5 * s) / np.cos(((theta + np.pi / 6.0) % (np.pi / 3.0)) - np.pi / 6.0)


def _helical_thread_radius_offset(
    theta: np.ndarray, z: np.ndarray, pitch_m: float, thread_depth_m: float, z_min: float, z_max: float, taper_m: float
) -> np.ndarray:
    """Smooth sinusoidal helical thread profile in ``[0, thread_depth_m]`` with end tapers."""
    wave = 0.5 * (1.0 + np.cos(2.0 * np.pi * (z / pitch_m) - theta))
    if taper_m <= 0.0:
        return thread_depth_m * wave
    taper = np.minimum(np.clip((z - z_min) / taper_m, 0.0, 1.0), np.clip((z_max - z) / taper_m, 0.0, 1.0))
    return thread_depth_m * wave * taper


def _quad_strip_faces(ring0: np.ndarray, ring1: np.ndarray, *, flip: bool = False) -> np.ndarray:
    """Triangulate closed circumferential quad strips between matched vertex-index rings ``(..., n_theta)``."""
    v00, v10 = ring0, np.roll(ring0, -1, axis=-1)
    v01, v11 = ring1, np.roll(ring1, -1, axis=-1)
    tris = ((v00, v11, v10), (v00, v01, v11)) if flip else ((v00, v10, v11), (v00, v11, v01))
    return np.concatenate([np.stack(t, axis=-1).reshape(-1, 3) for t in tris], axis=0)


@functools.lru_cache(maxsize=64)
def _build_threaded_nut_mesh_cached(size_name: str, n_theta: int, n_z: int) -> trimesh.Trimesh:
    spec = get_metric_spec(size_name)
    multiple = {"hex": 6, "square": 8, "wing": 4}[spec.style]
    if n_theta < 12 or n_theta % multiple != 0:
        raise ValueError(f"n_theta must be a multiple of {multiple} and >= 12 for a {spec.style} nut, got {n_theta}.")
    if n_z < 8:
        raise ValueError(f"n_z must be >= 8, got {n_z}.")

    half_h = 0.5 * spec.nut_height_m
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float64)
    z_vals = np.linspace(-half_h, half_h, n_z + 1, dtype=np.float64)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)

    r_out = nut_outer_radius_at_angle(spec, thetas)
    outer_verts = np.stack(
        [
            np.broadcast_to(r_out * cos_t, (2, n_theta)),
            np.broadcast_to(r_out * sin_t, (2, n_theta)),
            np.broadcast_to(np.array([[-half_h], [half_h]]), (2, n_theta)),
        ],
        axis=-1,
    ).reshape(-1, 3)

    taper_m = min(0.75 * spec.pitch_m, 0.25 * spec.nut_height_m)
    ridge = _helical_thread_radius_offset(
        thetas[None, :], z_vals[:, None], spec.pitch_m, 0.65 * spec.thread_depth_m, -half_h, half_h, taper_m
    )
    r_in = (0.5 * spec.major_diameter_m + spec.radial_clearance_m) - ridge
    inner_verts = np.stack(
        [r_in * cos_t[None, :], r_in * sin_t[None, :], np.broadcast_to(z_vals[:, None], r_in.shape)], axis=-1
    ).reshape(-1, 3)

    verts = np.vstack([outer_verts, inner_verts])
    out_rings = np.arange(2 * n_theta, dtype=np.int64).reshape(2, n_theta)
    in_rings = (2 * n_theta + np.arange((n_z + 1) * n_theta, dtype=np.int64)).reshape(n_z + 1, n_theta)
    faces = np.vstack(
        [
            _quad_strip_faces(out_rings[0], out_rings[1]),
            _quad_strip_faces(in_rings[:-1], in_rings[1:], flip=True),
            _quad_strip_faces(out_rings[0], in_rings[0], flip=True),
            _quad_strip_faces(out_rings[1], in_rings[-1]),
        ]
    )
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def build_threaded_nut_mesh(size_name: str, n_theta: int = 72, n_z: int = 32) -> trimesh.Trimesh:
    """Build a watertight 3D mesh for a hex, square, or wing nut with an internal helical thread."""
    return _build_threaded_nut_mesh_cached(size_name, n_theta, n_z).copy()


@functools.lru_cache(maxsize=64)
def _build_threaded_bolt_mesh_cached(size_name: str, n_theta: int, n_z_shaft: int | None) -> trimesh.Trimesh:
    spec = get_metric_spec(size_name)
    if n_z_shaft is None:
        n_z_shaft = max(48, round(3.3 * spec.bolt_height_m / spec.pitch_m))
    if n_theta < 12:
        raise ValueError(f"n_theta must be >= 12, got {n_theta}.")
    if n_z_shaft < 12:
        raise ValueError(f"n_z_shaft must be >= 12, got {n_z_shaft}.")

    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float64)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    depth = 0.65 * spec.thread_depth_m
    r_minor = 0.5 * spec.major_diameter_m - depth
    z_flange, z_tip = spec.flange_height_m, spec.bolt_tip_z_offset_m
    taper_m = min(1.2 * spec.pitch_m, 0.20 * spec.bolt_height_m)

    z_shaft = np.linspace(z_flange, z_tip, n_z_shaft + 1, dtype=np.float64)
    ridge = _helical_thread_radius_offset(
        thetas[None, :], z_shaft[:, None], spec.pitch_m, depth, z_flange, z_tip, taper_m
    )
    lead_bevel = np.clip((z_tip - z_shaft[:, None]) / spec.pitch_m, 0.65, 1.0)
    r_shaft = (r_minor + ridge) * lead_bevel

    r_all = np.vstack([np.full((2, n_theta), spec.flange_radius_m, dtype=np.float64), r_shaft])
    z_all = np.concatenate([[0.0, z_flange], z_shaft])[:, None]
    ring_verts = np.stack(
        [r_all * cos_t[None, :], r_all * sin_t[None, :], np.broadcast_to(z_all, r_all.shape)], axis=-1
    )
    verts = np.vstack([ring_verts.reshape(-1, 3), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, z_tip]], dtype=np.float64)])

    total_rings = r_all.shape[0]
    rings = np.arange(total_rings * n_theta, dtype=np.int64).reshape(total_rings, n_theta)
    bot_c, top_c = total_rings * n_theta, total_rings * n_theta + 1
    bot_cap = np.stack([np.full(n_theta, bot_c, dtype=np.int64), np.roll(rings[0], -1), rings[0]], axis=-1)
    top_cap = np.stack([np.full(n_theta, top_c, dtype=np.int64), rings[-1], np.roll(rings[-1], -1)], axis=-1)
    faces = np.vstack([bot_cap, _quad_strip_faces(rings[:-1], rings[1:]), top_cap])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def build_threaded_bolt_mesh(size_name: str, n_theta: int = 48, n_z_shaft: int | None = None) -> trimesh.Trimesh:
    """Build a watertight 3D mesh for an upright threaded bolt with a cylindrical base flange."""
    return _build_threaded_bolt_mesh_cached(size_name, n_theta, n_z_shaft).copy()


# ---------------------------------------------------------------------------
# Batched PyTorch kinematics for nut engagement and thread rotation
# ---------------------------------------------------------------------------


def grip_tanh_gate(dist: torch.Tensor, inflection_m: float, sigma_m: float) -> torch.Tensor:
    """Smooth ``(0, 1)`` proximity gate ``0.5 * (1 - tanh((dist - inflection_m) / sigma_m))``."""
    if inflection_m <= 0.0:
        return torch.ones_like(dist)
    if sigma_m <= 0.0:
        return (dist <= inflection_m).to(dtype=dist.dtype)
    return 0.5 * (1.0 - torch.tanh((dist - inflection_m) / sigma_m))


def nut_engaged_on_bolt(
    nut_pos: torch.Tensor,
    nut_quat_xyzw: torch.Tensor,
    bolt_base_pos: torch.Tensor,
    major_diameter_m: torch.Tensor,
    bolt_height_m: torch.Tensor,
    flange_height_m: torch.Tensor,
    nut_height_m: torch.Tensor,
    radial_tolerance_m: float,
    max_tilt_rad: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Check whether each nut is coaxially seated on its matching bolt shaft; returns ``(engaged, depth, radial)``."""
    radial_dist = torch.hypot(nut_pos[..., 0] - bolt_base_pos[..., 0], nut_pos[..., 1] - bolt_base_pos[..., 1])
    qx, qy = nut_quat_xyzw[..., 0], nut_quat_xyzw[..., 1]
    level = (1.0 - 2.0 * (qx * qx + qy * qy)).abs().clamp(max=1.0) >= math.cos(max_tilt_rad)

    z_flange_top = bolt_base_pos[..., 2] + flange_height_m.unsqueeze(0)
    z_entry = z_flange_top + bolt_height_m.unsqueeze(0) + 0.5 * nut_height_m.unsqueeze(0)
    z_bottom = z_flange_top + 0.5 * nut_height_m.unsqueeze(0)
    axial_depth = (z_entry - nut_pos[..., 2]).clamp(min=0.0)
    axial_in_range = (nut_pos[..., 2] <= z_entry + 0.002) & (nut_pos[..., 2] >= z_bottom - 0.002)

    radial_limit = radial_tolerance_m + 0.25 * major_diameter_m.unsqueeze(0)
    engaged = (radial_dist <= radial_limit) & level & axial_in_range
    return engaged, axial_depth.clamp(max=bolt_height_m.unsqueeze(0)), radial_dist


def advance_screw_turns(
    engaged: torch.Tensor,
    prev_engaged: torch.Tensor,
    axial_depth_m: torch.Tensor,
    pitch_m: torch.Tensor,
    depth_baseline_m: torch.Tensor,
    turns: torch.Tensor,
    turns_best: torch.Tensor,
    nut_quat_xyzw: torch.Tensor,
    prev_nut_quat_xyzw: torch.Tensor,
    yaw_turns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance tightening turns via ``min(depth_turns, yaw_turns)``, rebasing yaw across disengagement."""
    first_engage = engaged & (depth_baseline_m < 0.0)
    depth_baseline_m = torch.where(first_engage, axial_depth_m, depth_baseline_m)
    continuously_engaged = engaged & prev_engaged & ~first_engage

    dq = quat_mul(nut_quat_xyzw.reshape(-1, 4), quat_conjugate(prev_nut_quat_xyzw.reshape(-1, 4))).view_as(
        nut_quat_xyzw
    )
    dq = torch.where(dq[..., 3:4] < 0.0, -dq, dq)
    delta_yaw_turns = -2.0 * torch.atan2(dq[..., 2], dq[..., 3]) / (2.0 * math.pi)

    yaw_turns = torch.where(first_engage, torch.zeros_like(yaw_turns), yaw_turns)
    yaw_turns = torch.where(continuously_engaged, yaw_turns + delta_yaw_turns, yaw_turns)

    depth_turns = (axial_depth_m - depth_baseline_m) / pitch_m.unsqueeze(0)
    turns = torch.where(engaged, torch.minimum(depth_turns, yaw_turns), turns)
    turns_gain = (turns - turns_best).clamp(min=0.0)
    return depth_baseline_m, turns, turns_best + turns_gain, turns_gain, nut_quat_xyzw.clone(), yaw_turns
