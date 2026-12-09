# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ISO metric threaded nuts and bolts, procedural watertight mesh builders, and thread kinematics.

Provides:
- :data:`METRIC_SPECS` for ISO metric coarse fasteners (``M4`` through ``M16``, plus optional
  square ``S`` and wing ``W`` variants).
- Watertight helical-thread mesh builders :func:`build_threaded_nut_mesh` and
  :func:`build_threaded_bolt_mesh` suitable for Newton SDF and hydroelastic contact generation.
- Batched PyTorch kinematics :func:`nut_engaged_on_bolt`, :func:`advance_screw_turns`, and
  :func:`grip_tanh_gate` for tracking nut-on-bolt thread engagement and screw turns.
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

METRIC_SIZES: tuple[str, ...] = (
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "M10",
    "M12",
    "M14",
    "M16",
)
"""Canonical ordered names for the metric fastener sizes ``M4`` through ``M16``.

Appending a :data:`NUT_STYLE_SUFFIXES` key swaps the hex nut for a square (``"M8S"``) or
wing (``"M8W"``) nut on the same bolt.
"""

DEFAULT_NUT_SIZES: tuple[str, ...] = (
    "M8",
    "M8S",
    "M8W",
)
"""Default nut set covering all three shapes (hex, square, and wing) at M8."""

NUT_STYLE_SUFFIXES: dict[str, str] = {"S": "square", "W": "wing"}
NUT_STYLE_SYMMETRY: dict[str, int] = {"hex": 6, "square": 4, "wing": 2}

WING_TIP_RADIUS_PER_FLATS: float = 1.0
WING_HALF_THICKNESS_PER_FLATS: float = 0.12

BOLT_COLOUR: tuple[float, float, float] = (0.52, 0.56, 0.62)

# Nominal steel-on-steel and tabletop friction coefficients.
NUT_STATIC_FRICTION: float = 0.6
NUT_DYNAMIC_FRICTION: float = 0.5
BOLT_STATIC_FRICTION: float = 0.4
BOLT_DYNAMIC_FRICTION: float = 0.3
TABLE_STATIC_FRICTION: float = 0.5
TABLE_DYNAMIC_FRICTION: float = 0.4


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
        """Rotational symmetry order of the nut outline about its bore axis (hex 6, square 4, wing 2)."""
        return NUT_STYLE_SYMMETRY[self.style]

    @property
    def across_corners_m(self) -> float:
        """Nut widest outer diameter across corners or wing tips [m]."""
        if self.style == "square":
            return math.sqrt(2.0) * self.across_flats_m
        if self.style == "wing":
            return 2.0 * WING_TIP_RADIUS_PER_FLATS * self.across_flats_m
        return 2.0 * self.across_flats_m / math.sqrt(3.0)

    @property
    def outer_radius_m(self) -> float:
        """Nut circumradius (half of :attr:`across_corners_m`) [m]."""
        return 0.5 * self.across_corners_m

    @property
    def thread_depth_m(self) -> float:
        """ISO fundamental triangle thread depth ``0.54127 * P`` [m]."""
        return 0.54127 * self.pitch_m

    @property
    def bolt_tip_z_offset_m(self) -> float:
        """Height of the bolt tip above the table top ``flange_height_m + bolt_height_m`` [m]."""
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
    stem = raw
    style = "hex"
    if stem and stem[-1] in NUT_STYLE_SUFFIXES:
        style = NUT_STYLE_SUFFIXES[stem[-1]]
        stem = stem[:-1]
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
    mass_scale = (area_spec - bore_area) / (area_base - bore_area)
    return dataclasses.replace(spec, mass_kg=base.mass_kg * mass_scale)


def validate_nut_sizes(sizes: Sequence[str]) -> tuple[str, ...]:
    """Validate and canonicalize a non-empty sequence of distinct metric fastener names."""
    if not sizes:
        raise ValueError("nut_sizes must contain at least one metric size.")
    resolved = tuple(get_metric_spec(s).name for s in sizes)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"Duplicate entries in nut_sizes: {resolved}.")
    return resolved


def nut_prim_name(size_name: str) -> str:
    """USD prim name for a nut of ``size_name``."""
    return f"Nut_{get_metric_spec(size_name).name}"


def bolt_prim_name(size_name: str) -> str:
    """USD prim name for a bolt of ``size_name``."""
    return f"Bolt_{get_metric_spec(size_name).name}"


def thread_sdf_resolution(
    base_resolution: int,
    extent_m: float,
    padding_m: float,
    pitch_m: float,
    voxels_per_pitch: float,
) -> int:
    """Compute an 8-aligned Newton SDF grid resolution preserving at least ``voxels_per_pitch`` voxels per pitch."""
    needed = math.ceil((extent_m + 2.0 * padding_m) / pitch_m * voxels_per_pitch)
    res = max(base_resolution, needed)
    return int(math.ceil(res / 8.0) * 8)


# ---------------------------------------------------------------------------
# Watertight 3D helical-thread mesh builders
# ---------------------------------------------------------------------------


def _hex_outer_radius_at_angle(theta: np.ndarray, across_flats_m: float) -> np.ndarray:
    sector = np.pi / 3.0
    local_angle = ((theta + np.pi / 6.0) % sector) - np.pi / 6.0
    return (0.5 * across_flats_m) / np.cos(local_angle)


def nut_outer_radius_at_angle(spec: MetricThreadSpec, theta: np.ndarray) -> np.ndarray:
    """Outer wall radius of the nut at polar angle ``theta`` in its local frame [m]."""
    theta = np.asarray(theta, dtype=np.float64)
    s = spec.across_flats_m
    if spec.style == "square":
        local_angle = ((theta + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0
        return (0.5 * s) / np.cos(local_angle)
    if spec.style == "wing":
        off_axis = np.abs(np.sin(theta))
        with np.errstate(divide="ignore"):
            plate = np.where(off_axis > 0.0, WING_HALF_THICKNESS_PER_FLATS * s / off_axis, np.inf)
        return np.maximum(0.5 * s, np.minimum(plate, WING_TIP_RADIUS_PER_FLATS * s))
    return _hex_outer_radius_at_angle(theta, s)


def _helical_thread_radius_offset(
    theta: np.ndarray,
    z: np.ndarray,
    pitch_m: float,
    thread_depth_m: float,
    z_min: float,
    z_max: float,
    lead_taper_m: float,
) -> np.ndarray:
    """Smooth sinusoidal helical thread profile in ``[0, thread_depth_m]`` with end tapers."""
    phase = 2.0 * np.pi * (z / pitch_m) - theta
    wave = 0.5 * (1.0 + np.cos(phase))
    if lead_taper_m > 0.0:
        taper_low = np.clip((z - z_min) / lead_taper_m, 0.0, 1.0)
        taper_high = np.clip((z_max - z) / lead_taper_m, 0.0, 1.0)
        taper = np.minimum(taper_low, taper_high)
    else:
        taper = np.ones_like(z)
    return thread_depth_m * wave * taper


@functools.lru_cache(maxsize=64)
def build_threaded_nut_mesh(
    size_name: str,
    n_theta: int = 72,
    n_z: int = 32,
) -> trimesh.Trimesh:
    """Build a watertight 3D mesh for a hex, square, or wing nut with an internal helical thread.

    Origin is at the nut's geometric centre ``z in [-h/2, +h/2]``.
    """
    spec = get_metric_spec(size_name)
    multiple = {"hex": 6, "square": 8, "wing": 4}[spec.style]
    if n_theta < 12 or n_theta % multiple != 0:
        raise ValueError(f"n_theta must be a multiple of {multiple} and >= 12 for a {spec.style} nut, got {n_theta}.")
    if n_z < 8:
        raise ValueError(f"n_z must be >= 8, got {n_z}.")

    half_h = 0.5 * spec.nut_height_m
    z_vals = np.linspace(-half_h, half_h, n_z + 1, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float64)

    r_outer_ring = nut_outer_radius_at_angle(spec, thetas)
    r_major_nut = 0.5 * spec.major_diameter_m + spec.radial_clearance_m
    depth = 0.65 * spec.thread_depth_m
    taper_m = min(0.75 * spec.pitch_m, 0.25 * spec.nut_height_m)

    outer_verts = np.empty((2 * n_theta, 3), dtype=np.float64)
    inner_verts = np.empty(((n_z + 1) * n_theta, 3), dtype=np.float64)

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for ring, z in enumerate((-half_h, half_h)):
        row = slice(ring * n_theta, (ring + 1) * n_theta)
        outer_verts[row, 0] = r_outer_ring * cos_t
        outer_verts[row, 1] = r_outer_ring * sin_t
        outer_verts[row, 2] = z

    for iz, z in enumerate(z_vals):
        row = slice(iz * n_theta, (iz + 1) * n_theta)
        z_arr = np.full_like(thetas, z)
        inward_ridge = _helical_thread_radius_offset(thetas, z_arr, spec.pitch_m, depth, -half_h, half_h, taper_m)
        r_inner = r_major_nut - inward_ridge
        inner_verts[row, 0] = r_inner * cos_t
        inner_verts[row, 1] = r_inner * sin_t
        inner_verts[row, 2] = z

    verts = np.vstack([outer_verts, inner_verts])
    inner_offset = 2 * n_theta
    faces: list[tuple[int, int, int]] = []

    def idx_out(iz: int, it: int) -> int:
        return (iz // n_z) * n_theta + (it % n_theta)

    def idx_in(iz: int, it: int) -> int:
        return inner_offset + iz * n_theta + (it % n_theta)

    for it in range(n_theta):
        v00, v10, v01, v11 = idx_out(0, it), idx_out(0, it + 1), idx_out(n_z, it), idx_out(n_z, it + 1)
        faces.append((v00, v10, v11))
        faces.append((v00, v11, v01))

    for iz in range(n_z):
        for it in range(n_theta):
            v00, v10, v01, v11 = idx_in(iz, it), idx_in(iz, it + 1), idx_in(iz + 1, it), idx_in(iz + 1, it + 1)
            faces.append((v00, v11, v10))
            faces.append((v00, v01, v11))

    for it in range(n_theta):
        o0, o1, i0, i1 = idx_out(0, it), idx_out(0, it + 1), idx_in(0, it), idx_in(0, it + 1)
        faces.append((o0, i1, o1))
        faces.append((o0, i0, i1))

    for it in range(n_theta):
        o0, o1, i0, i1 = idx_out(n_z, it), idx_out(n_z, it + 1), idx_in(n_z, it), idx_in(n_z, it + 1)
        faces.append((o0, o1, i1))
        faces.append((o0, i1, i0))

    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


@functools.lru_cache(maxsize=64)
def build_threaded_bolt_mesh(
    size_name: str,
    n_theta: int = 48,
    n_z_shaft: int | None = None,
) -> trimesh.Trimesh:
    """Build a watertight 3D mesh for an upright threaded bolt with a cylindrical base flange.

    Origin is at the bottom of the flange ``z = 0``, rising to ``z = spec.bolt_tip_z_offset_m``.
    """
    spec = get_metric_spec(size_name)
    if n_z_shaft is None:
        n_z_shaft = max(48, round(3.3 * spec.bolt_height_m / spec.pitch_m))
    if n_theta < 12:
        raise ValueError(f"n_theta must be >= 12, got {n_theta}.")
    if n_z_shaft < 12:
        raise ValueError(f"n_z_shaft must be >= 12, got {n_z_shaft}.")

    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False, dtype=np.float64)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    r_major_bolt = 0.5 * spec.major_diameter_m
    depth = 0.65 * spec.thread_depth_m
    r_minor_bolt = r_major_bolt - depth
    z_flange = spec.flange_height_m
    z_tip = spec.bolt_tip_z_offset_m
    taper_m = min(1.2 * spec.pitch_m, 0.20 * spec.bolt_height_m)

    z_shaft = np.linspace(z_flange, z_tip, n_z_shaft + 1, dtype=np.float64)
    total_rings = 2 + (n_z_shaft + 1)
    ring_verts = np.empty((total_rings * n_theta, 3), dtype=np.float64)

    for ir, z in enumerate((0.0, z_flange)):
        row = slice(ir * n_theta, (ir + 1) * n_theta)
        ring_verts[row, 0] = spec.flange_radius_m * cos_t
        ring_verts[row, 1] = spec.flange_radius_m * sin_t
        ring_verts[row, 2] = z

    for iz, z in enumerate(z_shaft):
        ir = 2 + iz
        row = slice(ir * n_theta, (ir + 1) * n_theta)
        z_arr = np.full_like(thetas, z)
        ridge = _helical_thread_radius_offset(thetas, z_arr, spec.pitch_m, depth, z_flange, z_tip, taper_m)
        lead_bevel = np.clip((z_tip - z) / spec.pitch_m, 0.65, 1.0)
        r_ring = (r_minor_bolt + ridge) * lead_bevel
        ring_verts[row, 0] = r_ring * cos_t
        ring_verts[row, 1] = r_ring * sin_t
        ring_verts[row, 2] = z

    bottom_centre_idx = total_rings * n_theta
    top_centre_idx = bottom_centre_idx + 1
    centres = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, z_tip]], dtype=np.float64)
    verts = np.vstack([ring_verts, centres])

    faces: list[tuple[int, int, int]] = []

    def r_idx(ir: int, it: int) -> int:
        return ir * n_theta + (it % n_theta)

    for it in range(n_theta):
        faces.append((bottom_centre_idx, r_idx(0, it + 1), r_idx(0, it)))

    for ir in range(total_rings - 1):
        for it in range(n_theta):
            v00, v10, v01, v11 = r_idx(ir, it), r_idx(ir, it + 1), r_idx(ir + 1, it), r_idx(ir + 1, it + 1)
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))

    last_ring = total_rings - 1
    for it in range(n_theta):
        faces.append((top_centre_idx, r_idx(last_ring, it), r_idx(last_ring, it + 1)))

    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


# ---------------------------------------------------------------------------
# Batched PyTorch kinematics for nut engagement and thread rotation
# ---------------------------------------------------------------------------


def grip_tanh_gate(dist: torch.Tensor, inflection_m: float, sigma_m: float) -> torch.Tensor:
    """Smooth ``[0, 1]`` proximity gate that stays near 1 below ``inflection_m`` and rolls off over ``sigma_m``."""
    return 0.5 * (1.0 - torch.tanh((dist - inflection_m - 2.0 * sigma_m) / sigma_m))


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
    """Check whether each nut is coaxially seated on its matching bolt shaft.

    Args:
        nut_pos: Nut centres in env-local frame, ``(N, K, 3)`` [m].
        nut_quat_xyzw: Nut orientations ``(x, y, z, w)``, ``(N, K, 4)``.
        bolt_base_pos: Bolt base centres on tabletop, ``(N, K, 3)`` [m].
        major_diameter_m: Nominal thread diameter per nut, ``(K,)`` [m].
        bolt_height_m: Threaded shaft length per bolt, ``(K,)`` [m].
        flange_height_m: Flange thickness per bolt, ``(K,)`` [m].
        nut_height_m: Nut thickness per nut, ``(K,)`` [m].
        radial_tolerance_m: Allowed radial XY offset from bolt axis [m].
        max_tilt_rad: Maximum tilt of nut Z-axis from vertical [rad].

    Returns:
        ``(engaged, axial_depth_m, radial_dist_m)``, each of shape ``(N, K)``.
    """
    dx = nut_pos[..., 0] - bolt_base_pos[..., 0]
    dy = nut_pos[..., 1] - bolt_base_pos[..., 1]
    radial_dist = torch.hypot(dx, dy)

    qx = nut_quat_xyzw[..., 0]
    qy = nut_quat_xyzw[..., 1]
    nut_z_world_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    cos_tilt = nut_z_world_z.abs().clamp(max=1.0)
    level = cos_tilt >= math.cos(max_tilt_rad)

    z_flange_top = bolt_base_pos[..., 2] + flange_height_m.unsqueeze(0)
    z_bolt_tip = z_flange_top + bolt_height_m.unsqueeze(0)
    z_entry = z_bolt_tip + 0.5 * nut_height_m.unsqueeze(0)
    z_bottom = z_flange_top + 0.5 * nut_height_m.unsqueeze(0)
    axial_depth = (z_entry - nut_pos[..., 2]).clamp(min=0.0)
    axial_in_range = (nut_pos[..., 2] <= z_entry + 0.002) & (nut_pos[..., 2] >= z_bottom - 0.002)

    radial_limit = radial_tolerance_m + 0.25 * major_diameter_m.unsqueeze(0)
    engaged = (radial_dist <= radial_limit) & level & axial_in_range
    return engaged, axial_depth.clamp(max=bolt_height_m.unsqueeze(0)), radial_dist


def advance_screw_turns(
    engaged: torch.Tensor,
    axial_depth_m: torch.Tensor,
    pitch_m: torch.Tensor,
    depth_baseline_m: torch.Tensor,
    turns: torch.Tensor,
    turns_best: torch.Tensor,
    nut_quat_xyzw: torch.Tensor,
    prev_nut_quat_xyzw: torch.Tensor,
    yaw_turns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Advance tightening turns per nut, coupling thread descent and tightening yaw.

    Measuring ``min(depth_turns, yaw_turns)`` since first engagement ensures that neither
    axial slip without rotation nor free-spinning on the tip without descent can earn progress.
    """
    first_engage = engaged & (depth_baseline_m < 0.0)
    depth_baseline_m = torch.where(first_engage, axial_depth_m, depth_baseline_m)
    ref_quat = torch.where(first_engage.unsqueeze(-1), nut_quat_xyzw, prev_nut_quat_xyzw)

    dq = quat_mul(nut_quat_xyzw.reshape(-1, 4), quat_conjugate(ref_quat.reshape(-1, 4))).view_as(nut_quat_xyzw)
    dq = torch.where(dq[..., 3:4] < 0.0, -dq, dq)
    delta_yaw_turns = -2.0 * torch.atan2(dq[..., 2], dq[..., 3]) / (2.0 * math.pi)

    yaw_turns = torch.where(first_engage, torch.zeros_like(yaw_turns), yaw_turns)
    yaw_turns = torch.where(engaged, yaw_turns + delta_yaw_turns, yaw_turns)
    prev_nut_quat_xyzw = torch.where(engaged.unsqueeze(-1), nut_quat_xyzw, prev_nut_quat_xyzw)

    depth_turns = (axial_depth_m - depth_baseline_m) / pitch_m.unsqueeze(0)
    turns = torch.where(engaged, torch.minimum(depth_turns, yaw_turns), turns)
    turns_gain = (turns - turns_best).clamp(min=0.0)
    return depth_baseline_m, turns, turns_best + turns_gain, turns_gain, prev_nut_quat_xyzw, yaw_turns
