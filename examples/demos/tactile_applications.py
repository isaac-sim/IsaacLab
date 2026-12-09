# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Interactive hydroelastic tactile applications demo with Flexiv Rizon 4s and Sharpa Wave.

A fixed horizontal 5-ring tactile drum sits in front of the Flexiv Rizon 4s + Sharpa Wave robot.
The hand holds a pointing gesture with the **index fingertip lying flat on top of the active ring**,
while the remaining fingers curl out of the way. Cycle across the five rings to explore five robotic
tactile sensing applications on a live 240x240 hydroelastic deformation map via
:class:`isaaclab_newton.sensors.TactileSensor`.

Each ring targets a distinct real-world tactile application (adding new rings only requires appending
to :data:`RING_SPECS`):

- **Ring 0 — Pattern decoding**: raised upright ``ISAAC LAB 3`` embossed text for tactile reading
  (inspired by Schneider et al., *Tactile MNIST: Benchmarking Active Tactile Perception*, NeurIPS
  2026).
- **Ring 1 — Holes & gaps**: negative-relief inspection features (staggered blind pits, axial keyway
  slots, and circumferential grooves).
- **Ring 2 — Precision assembly**: miniature fastener drive heads (hex, Phillips, Torx, slotted),
  10/12/14-tooth spur gears, PCB traces/vias, QFP IC packages, and micro-pin headers.
- **Ring 3 — Surface textures**: directional and isotropic micro-textures (diamond knurl, one-way
  sawtooth ratchet, and helical thread).
- **Ring 4 — Human-Robot Interaction**: stationary radial artery pulse (inspired by Almheiri et al.,
  SII 2026, https://doi.org/10.1109/SII64115.2026.11404568; a prismatic kinematic drive oscillating
  under the still fingertip with a 72 BPM systolic + dicrotic heartbeat waveform) at ``0 deg``, plus a
  procedurally synthesized dermal fingerprint relief (oriented Gabor ulnar loop ridges; synthetic,
  non-biometric) at ``180 deg``.

Demo-specific physics tuning (diverging from defaults to showcase the tactile sensor smoothly):

- **Hydroelastic SDF resolution & stiffness**: drum rings use ``sdf_max_resolution = 192`` (~0.46 mm
  voxel pitch across the padded 78 mm ring diameter) to resolve millimeter-scale embossed text, fastener
  drives, gears, and PCB traces, while Ring 4's compact 18 mm fingerprint slab uses a dedicated
  ``sdf_max_resolution = 176`` (~0.15 mm pitch) to capture 0.55 mm dermal ridges. Narrow-band SDF
  bounds (``+/-4..5 mm``) keep build time and GPU memory small, ``HYDRO_GAP = 1 mm`` matches the
  hydroelastic contact band, and ``PAD_KH = 2e7`` vs. ``DRUM_KH = 1e9 Pa/m`` ensures compliance is
  concentrated in the elastomer fingerpad.
- **Hydroelastic contact impedance (``HYDRO_SOLIMP``)**: sets ``mujoco:geom_solimp = (0.05, 0.05, 0.001, 0.5, 2.0)``
  (vs. MuJoCo's default ``(0.9, 0.95, ...)``) on the hydroelastic index pad and drum surfaces only,
  eliminating rigid velocity-space kickback against the spinning curved drum while preserving resting
  hydroelastic stiffness ``k_h``.
- **Critically damped joint PD gains (``zeta = 1.0``)**: every Rizon 4s and Sharpa Wave actuator uses
  ``damping = 2 * sqrt(stiffness * M_ii)`` from the operating-pose diagonal inertia ``M_ii`` (neither
  underdamped nor overdamped); finger self-collisions remain enabled.

Controls (with the Newton GL window focused):

- ``1`` .. ``5`` (or ``left`` / ``right``): move the index finger to ring 0 .. 4.
- ``up`` / ``down``: lift / press the index finger deeper into the active ring.
- ``s``: toggle spinning on the active ring (``a``: spin/stop all rings).
- ``r``: reset finger press depth to default contact.

.. code-block:: bash

    uv run isaaclab demo tactile-applications
    uv run isaaclab demo tactile-applications --auto_demo
    uv run isaaclab demo tactile-applications --ring 4 --press_mm 2.8

    # Record the scripted 40.5 s 5-ring showcase MP4 (side-by-side viewport, tactile map, colorbar):
    uv run --extra video isaaclab demo tactile-applications --video --video_path tactile_applications_demo.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from isaaclab.app import add_launcher_args, launch_simulation

DEFAULT_PRESS_MM = 2.8

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--ring", type=int, default=0, choices=range(5), help="Starting ring index (0..4).")
parser.add_argument("--press_mm", type=float, default=DEFAULT_PRESS_MM, help="Initial indentation [mm] (<0 hovers).")
parser.add_argument("--pool_size", type=int, default=1, choices=(1, 2, 4), help="2D max-pooling factor on 240x240 map.")
parser.add_argument("--ring_speed_deg_s", type=float, default=36.0, help="Starting angular speed of rings [deg/s].")
parser.add_argument("--no_spin", action="store_true", help="Start with all rings stationary.")
parser.add_argument("--show_patch", action="store_true", help="Enable Newton hydroelastic contact surface output.")
parser.add_argument("--auto_demo", action="store_true", help="Cycle the index finger across all five spinning rings.")
parser.add_argument("--cycle_sec", type=float, default=10.5, help="Seconds per ring in --auto_demo.")
parser.add_argument("--save_tactile_png", type=Path, default=None, help="Optional path to save the final tactile PNG.")
parser.add_argument(
    "--video", action="store_true", help="Record the scripted 5-ring showcase MP4 (side-by-side with depth colorbar)."
)
parser.add_argument(
    "--video_path",
    type=Path,
    default=Path("tactile_applications_demo.mp4"),
    help="Output MP4 path when --video is set.",
)
parser.add_argument("--log_interval", type=int, default=60, help="Steps between terminal peak-depth summaries.")
parser.add_argument("--max_steps", type=int, default=-1, help="Stop after this many steps; negative runs forever.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton"])
args_cli = parser.parse_args()
if args_cli.log_interval < 1 or args_cli.max_steps == 0 or args_cli.max_steps < -1:
    parser.error("--log_interval must be >= 1 and --max_steps must be positive or -1.")

import newton
import newton.utils
import torch
import trimesh
import warp as wp
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import HydroelasticSDFCfg, MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_newton.sensors import TactileSensor, TactileSensorCfg
from isaaclab_newton.sim.schemas import NewtonCollisionCfg, NewtonSDFCollisionCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from newton._src.geometry.sdf_texture import TextureSDFData
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation

from pxr import Gf, Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim.schemas import UsdPhysicsCollisionCfg, UsdPhysicsRigidBodyCfg, apply_articulation_root_properties
from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.sim.spawners.meshes.meshes import _spawn_mesh_geom_from_mesh
from isaaclab.sim.spawners.meshes.meshes_cfg import MeshCfg
from isaaclab.sim.spawners.spawner_cfg import RigidObjectSpawnerCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.visualizers import VisualizerCfg

if TYPE_CHECKING:
    from isaaclab_visualizers.newton import NewtonGLVisualizer

# ---------------------------------------------------------------------------
# Constants: horizontal 5-ring tactile drum & pointing Sharpa Wave index finger
# ---------------------------------------------------------------------------

ASSET_NAME = "flexiv_rizon4s_sharpa_wave"
MAP_SIZE = 240
SIM_DT = 1.0 / 60.0
NUM_SUBSTEPS = 8

_TACTILE_GROUP, _ROBOT_GROUP = 10, 2

PAD_KH = 2.0e7  # Compliant elastomer pad pressure gradient [Pa/m] (~2 N at 1 mm over 1 cm^2)
DRUM_KH = 1.0e9  # Rigid drum rings [Pa/m]
KH_RATIO_MIN, KH_RATIO_MAX = 1.0, 500.0
SDF_RES_PRESETS: tuple[int, ...] = (32, 64, 128, 192)
HYDRO_GAP = 0.001  # Contact gap [m]
REFERENCE_SEARCH = 0.002  # SensorTactile undeformed surface search [m]

# Demo-specific MJWarp contact impedance override for hydroelastic pad/drum pairs (default MuJoCo
# solimp is (0.9, 0.95, 0.001, 0.5, 2.0)). Keeping d_max=0.95 on soft multi-contact hydroelastic
# patches preserves resting stiffness k_h but acts like a 95%-rigid wall in velocity space, causing
# unilateral bounce against the spinning curved drum; lowering d to 0.05 eliminates the kickback.
HYDRO_SOLIMP: tuple[float, float, float, float, float] = (0.05, 0.05, 0.001, 0.5, 2.0)

# Drum local frame: X_drum = -Y_world (UP on tactile image), Y_drum = +X_world (+theta -> LEFT->RIGHT),
# Z_drum = +Z_world (top surface at theta = +pi/2).
DRUM_CENTER_W = np.array([0.56, 0.0, 0.24], dtype=np.float64)
DRUM_QUAT_XYZW = (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))  # -90 deg about world Z (x, y, z, w)
DRUM_RING_RADIUS_M = 0.038  # Nominal outer surface radius [m]
DRUM_RING_HALF_H_M = 0.011  # Each ring is 22 mm wide axially [m]
DRUM_RING_PITCH_M = 0.028  # 28 mm centre-to-centre spacing along drum axis [m]
DRUM_SDF_RESOLUTION = 192  # ~0.40 mm voxel pitch across the 78 mm ring diameter for sub-mm micro-patterns

# Pointing hand posture: index finger straight & flat; other fingers and thumb curled clear of the drum.
POINTING_HAND_RAD: dict[str, float] = {
    "right_index_MCP_FE": 0.0,
    "right_index_MCP_AA": 0.0,
    "right_index_PIP": 0.0,
    "right_index_DIP": 0.0,
    "right_thumb_CMC_FE": math.radians(-8.0),
    "right_thumb_CMC_AA": math.radians(15.0),
    "right_thumb_MCP_FE": math.radians(35.0),
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": math.radians(55.0),
    **{f"right_{f}_MCP_FE": math.radians(78.0) for f in ("middle", "ring", "pinky")},
    **{f"right_{f}_MCP_AA": 0.0 for f in ("middle", "ring", "pinky")},
    **{f"right_{f}_PIP": math.radians(88.0) for f in ("middle", "ring", "pinky")},
    **{f"right_{f}_DIP": math.radians(65.0) for f in ("middle", "ring", "pinky")},
    "right_pinky_CMC": math.radians(10.0),
}

PRESS_MIN_MM, PRESS_MAX_MM = -8.0, 4.0
HOVER_CLEARANCE_MM = 8.0
TRANSIT_DURATION_S = 0.45

# Inferno-like colormap stops matching Newton's example_sensor_tactile.
_COLOR_STOPS = np.array(
    [[0.00, 0.00, 0.02], [0.26, 0.04, 0.41], [0.73, 0.22, 0.33], [0.98, 0.55, 0.04], [0.99, 1.00, 0.64]],
    dtype=np.float32,
)
_OFF_SKIN_RGB = np.array([0.16, 0.16, 0.16], dtype=np.float32)


# ---------------------------------------------------------------------------
# Procedural ring mesh builders (append to RING_SPECS to add new applications)
# ---------------------------------------------------------------------------


def _polar_solid_mesh(xs_m: np.ndarray, thetas_rad: np.ndarray, r_grid_m: np.ndarray) -> trimesh.Trimesh:
    """Closed solid of revolution about drum local X with radius ``r_grid_m[ix, itheta]``."""
    nx, nt = len(xs_m) - 1, len(thetas_rad)
    verts = np.stack(
        (
            np.repeat(xs_m[:, None], nt, axis=1),
            r_grid_m * np.cos(thetas_rad)[None, :],
            r_grid_m * np.sin(thetas_rad)[None, :],
        ),
        axis=-1,
    ).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nx), np.arange(nt), indexing="ij")
    jn = (j + 1) % nt
    v00, v01, v10, v11 = i * nt + j, i * nt + jn, (i + 1) * nt + j, (i + 1) * nt + jn
    faces = np.concatenate((np.stack((v00, v01, v11), -1).reshape(-1, 3), np.stack((v00, v11, v10), -1).reshape(-1, 3)))
    bot, top = len(verts), len(verts) + 1
    verts = np.vstack((verts, [[xs_m[0], 0.0, 0.0], [xs_m[-1], 0.0, 0.0]]))
    jj = np.arange(nt)
    caps = np.concatenate(
        (
            np.stack((np.full(nt, bot), (jj + 1) % nt, jj), -1),
            np.stack((np.full(nt, top), nx * nt + jj, nx * nt + (jj + 1) % nt), -1),
        )
    )
    mesh = trimesh.Trimesh(vertices=verts, faces=np.concatenate((faces, caps)), process=True)
    mesh.fix_normals()
    return mesh


def _ring_grid(
    r_base: float, nx: int = 113, nt: int = 960
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xs, th, x_grid, th_grid, s_grid)`` polar surface coordinates for a drum ring."""
    xs = np.linspace(-DRUM_RING_HALF_H_M, DRUM_RING_HALF_H_M, nx)
    th = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False)
    x_grid, th_grid = np.meshgrid(xs, th, indexing="ij")
    return xs, th, x_grid, th_grid, th_grid * r_base


def _finish_ring(xs: np.ndarray, th: np.ndarray, r_grid: np.ndarray) -> trimesh.Trimesh:
    """Apply rounded axial edge bevels to ``r_grid`` and build a watertight polar mesh."""
    u = np.clip(1.0 - (DRUM_RING_HALF_H_M - np.abs(xs)) / 0.0014, 0.0, 1.0)
    return _polar_solid_mesh(xs, th, r_grid - (0.0010 * u**2)[:, None])


def _spherical_cap(dx: np.ndarray, ds: np.ndarray, radius: float, height: float) -> np.ndarray:
    """Spherical dome/bowl profile of ``height`` within ``radius``."""
    return height * np.sqrt(np.clip(1.0 - (dx**2 + ds**2) / radius**2, 0.0, 1.0))


def _build_pattern_decoding_ring(text: str = "ISAAC LAB 3") -> trimesh.Trimesh:
    """Ring 0 (Pattern decoding): raised upright ``ISAAC LAB 3`` embossed text."""
    r_base, relief = DRUM_RING_RADIUS_M - 0.0016, 0.0016
    w_px, h_px = 2048, 220
    img = Image.new("L", (w_px, h_px), 0)
    draw = ImageDraw.Draw(img)
    phrase = f"{text}   ·   {text}   ·   "
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 112)
        while draw.textbbox((0, 0), phrase, font=font)[2] > int(w_px * 0.96):
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font.size - 4)
    except OSError:
        font = ImageFont.load_default()
    x0, y0, x1, y1 = draw.textbbox((0, 0), phrase, font=font)
    draw.text(((w_px - (x1 - x0)) / 2.0 - x0, (h_px - (y1 - y0)) / 2.0 - y0), phrase, fill=255, font=font)

    glyph = np.clip(gaussian_filter(np.asarray(img, np.float32) / 255.0, sigma=1.0, mode="wrap") * 1.35, 0.0, 1.0)
    xs, th, _, _, _ = _ring_grid(r_base, nx=129, nt=1080)
    # Row 0 -> +X_drum (UP on tactile map); start 'I' centered at theta = pi/2.
    th_shift = (th - 0.5 * math.pi) % (2.0 * math.pi)
    rows = np.clip(
        np.round((DRUM_RING_HALF_H_M - xs) / (2.0 * DRUM_RING_HALF_H_M) * (h_px - 1)).astype(int), 0, h_px - 1
    )
    cols = np.clip(np.round(th_shift / (2.0 * math.pi) * w_px).astype(int), 0, w_px - 1)
    return _finish_ring(xs, th, r_base + relief * glyph[np.ix_(rows, cols)])


def _build_holes_gaps_ring() -> trimesh.Trimesh:
    """Ring 1 (Holes & gaps): compact 60-deg sectors (2x around drum) of pits, keyway slots, and grooves."""
    r_base = DRUM_RING_RADIUS_M
    xs, th, x_grid, th_grid, _ = _ring_grid(r_base)
    th_half = th_grid % math.pi
    s_half = th_half * r_base
    span = (math.pi / 3.0) * r_base
    inner_x = np.abs(x_grid) < DRUM_RING_HALF_H_M - 0.0016
    cut = np.zeros_like(x_grid)

    # Sector 0 (0-60 deg): staggered round blind holes.
    in_a = th_half < math.pi / 3.0
    for row, x_c in enumerate((-0.0036, 0.0, 0.0036)):
        for k in range(5):
            bowl = _spherical_cap(x_grid - x_c, s_half - (k + 0.5 + 0.5 * (row % 2)) * span / 5.5, 0.0018, 0.0020)
            cut = np.where(in_a, np.maximum(cut, bowl), cut)

    # Sector 1 (60-120 deg): axial keyway slots; Sector 2 (120-180 deg): circumferential grooves.
    in_b = (th_half >= math.pi / 3.0) & (th_half < 2.0 * math.pi / 3.0)
    for k in range(5):
        slot = np.where((np.abs(s_half - (span + (k + 0.5) * span / 5.0)) < 0.0012) & inner_x, 0.0020, 0.0)
        cut = np.where(in_b, np.maximum(cut, slot), cut)
    grooves = 0.0016 * np.clip(np.cos(2.0 * math.pi * x_grid / 0.0028), 0.0, 1.0) ** 2
    cut = np.where((th_half >= 2.0 * math.pi / 3.0) & inner_x, np.maximum(cut, grooves), cut)
    return _finish_ring(xs, th, r_base - cut)


def _build_assembly_ring() -> trimesh.Trimesh:
    """Ring 2 (Precision assembly): fastener heads, spur gears, PCB traces/vias, QFP ICs, and micro-pin headers."""
    relief_h = 0.0015
    r_base = DRUM_RING_RADIUS_M - relief_h
    xs, th, x_grid, _, s_grid = _ring_grid(r_base, nx=129, nt=1080)
    span = (2.0 * math.pi / 3.0) * r_base
    height = np.zeros_like(x_grid)

    # Sector 0 (0-120 deg): Miniature screw/bolt heads (7.6 mm OD): hex socket, Phillips, Torx 6-lobe, slotted.
    fasteners = ("hex", "phillips", "torx", "slotted", "hex", "phillips", "torx")
    r_head = 0.0038
    for k, kind in enumerate(fasteners):
        ds = s_grid - (k + 0.5) * span / len(fasteners)
        rad, ang = np.hypot(x_grid, ds), np.arctan2(x_grid, ds)
        if kind == "hex":
            recess = rad < 0.00185 / np.cos(((ang + math.pi / 6.0) % (math.pi / 3.0)) - math.pi / 6.0)
        elif kind == "phillips":
            recess = ((np.abs(x_grid) < 0.00070) & (np.abs(ds) < 0.00275)) | (
                (np.abs(ds) < 0.00070) & (np.abs(x_grid) < 0.00275)
            )
        elif kind == "torx":
            recess = rad < (0.00175 + 0.00060 * np.cos(6.0 * ang))
        else:
            recess = (np.abs(x_grid) < 0.00075) & (rad < r_head - 0.0003)
        height = np.where((rad < r_head) & (~recess), relief_h, height)

    # Sector 1 (120-240 deg): Miniature spur gears (9.0 mm OD) with 10, 12, and 14 teeth.
    gears = (10, 12, 14, 10, 12, 14)
    for k, n_teeth in enumerate(gears):
        ds = s_grid - (span + (k + 0.5) * span / len(gears))
        rad, ang = np.hypot(x_grid, ds), np.arctan2(x_grid, ds)
        r_gear = 0.00390 + 0.00065 * np.clip(2.2 * np.cos(n_teeth * ang), -1.0, 1.0)
        height = np.where((rad < r_gear) & (rad > 0.00125), relief_h, height)

    # Sector 2 (240-360 deg): Multi-pitch PCB traces + vias, two QFP IC chips, and micro-pin headers.
    u_s = s_grid - 2.0 * span
    in_pcb = (u_s >= 0.0025) & (u_s <= 0.0325)
    jog = np.clip((u_s - 0.015) * 0.32, 0.0, 0.0011)
    for x_nom, half_w, has_via in (
        (-0.0038, 0.00046, True),
        (-0.0019, 0.00042, False),
        (-0.0002, 0.00038, True),
        (0.0013, 0.00035, False),
        (0.0026, 0.00033, True),
        (0.0038, 0.00030, False),
    ):
        height = np.where(in_pcb & (np.abs(x_grid - (x_nom + jog)) < half_w), relief_h, height)
        if has_via:
            for s_via, j_off in ((0.0080, 0.0), (0.0265, 0.0011)):
                height = np.where(np.hypot(x_grid - (x_nom + j_off), u_s - s_via) < 0.00085, relief_h, height)

    for s_ic in (0.0415, 0.0535):
        ds = u_s - s_ic
        height = np.where((np.abs(x_grid) < 0.0021) & (np.abs(ds) < 0.0021), relief_h, height)
        for off in (-0.002025, -0.000675, 0.000675, 0.002025):
            lead_s = (np.abs(x_grid - off) < 0.00035) & (np.abs(ds) >= 0.0021) & (np.abs(ds) <= 0.0041)
            lead_x = (np.abs(ds - off) < 0.00035) & (np.abs(x_grid) >= 0.0021) & (np.abs(x_grid) <= 0.0041)
            height = np.where(lead_s | lead_x, relief_h, height)

    coarse_rows = (-0.0040, -0.0020, 0.0, 0.0020, 0.0040)
    fine_rows = (-0.00375, -0.00225, -0.00075, 0.00075, 0.00225, 0.00375)
    for col_i, s_pin in enumerate((0.0610, 0.0630, 0.0650, 0.0676, 0.0691, 0.0706, 0.0721, 0.0736)):
        pin_r, x_rows = (0.00054, fine_rows) if col_i >= 3 else (0.00068, coarse_rows)
        for x_pin in x_rows:
            height = np.maximum(height, _spherical_cap(x_grid - x_pin, u_s - s_pin, pin_r, relief_h))

    return _finish_ring(xs, th, r_base + gaussian_filter(height, sigma=0.55, mode=("nearest", "wrap")))


def _build_surface_textures_ring() -> trimesh.Trimesh:
    """Ring 3 (Surface textures): 120 deg diamond knurl, 120 deg one-way sawtooth ratchet, 120 deg helical thread."""
    r_base = DRUM_RING_RADIUS_M - 0.0013
    xs, th, x_grid, th_grid, s_grid = _ring_grid(r_base)
    knurl = 0.0014 * np.clip(
        np.sin(math.pi * (x_grid + s_grid) / 0.0026) * np.sin(math.pi * (x_grid - s_grid) / 0.0026), 0.0, 1.0
    )
    tooth = 0.0014 * ((s_grid / 0.0046) % 1.0)
    thread = 0.0013 * (0.5 + 0.5 * np.sin(2.0 * math.pi * (x_grid + 0.30 * s_grid) / 0.0032))
    sector = np.floor(th_grid / (2.0 * math.pi / 3.0)).astype(int)
    return _finish_ring(xs, th, r_base + np.where(sector == 0, knurl, np.where(sector == 1, tooth, thread)))


def _radial_pulse_displacement_m(t_s: float, bpm: float) -> float:
    """Subtle biphasic radial artery heartbeat displacement [m] (gentle systolic + dicrotic wave)."""
    phi = (t_s * bpm / 60.0) % 1.0
    sig_sys = 0.040 if phi < 0.15 else 0.068
    return 0.00082 * math.exp(-0.5 * ((phi - 0.15) / sig_sys) ** 2) + 0.00050 * math.exp(
        -0.5 * ((phi - 0.40) / 0.080) ** 2
    )


def _build_radial_artery_mesh() -> trimesh.Trimesh:
    """Slim rounded radial artery vessel driven radially along +Z under Ring 4's wrist pad."""
    mesh = trimesh.creation.capsule(height=0.016, radius=0.00145, count=[16, 24])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(0.5 * math.pi, [1.0, 0.0, 0.0]))
    return mesh


def _build_fingerprint_pad_mesh() -> trimesh.Trimesh:
    """Watertight high-resolution synthetic upright fingerprint relief mounted at Ring 4's 180-deg position."""
    size_x_m, size_y_m, nx, ny, pitch_m, n_ori = 0.0184, 0.0180, 197, 193, 0.00055, 24
    x_m, y_m = np.meshgrid(
        np.linspace(-0.5 * size_x_m, 0.5 * size_x_m, nx),
        np.linspace(-0.5 * size_y_m, 0.5 * size_y_m, ny),
        indexing="ij",
    )
    dx_m, dy_m = size_x_m / (nx - 1), size_y_m / (ny - 1)

    # Upright portrait orientation (+u = apex at TOP, +v = LEFT) centered under the palmar contact zone.
    u_m, v_m, a_u, a_v = x_m, -(y_m + 0.0020), 0.0075, 0.0054
    # Procedurally synthesized Sherlock-Monro zero-pole field (1.35x zoom fits full apex-to-base anatomy).
    z = 1.35 * (u_m + 1j * v_m) * 1.0e3
    theta = 0.5 * np.angle((z - (0.85 + 0.20j)) / (z - (-3.3 - 2.4j))) + 0.5 * math.pi

    # 24-orientation iterative Gabor bank creates natural dermal ridges, bifurcations, core, and delta.
    k_rad = int(round(pitch_m * 2.2 / min(dx_m, dy_m)))
    ki, kj = np.mgrid[-k_rad : k_rad + 1, -k_rad : k_rad + 1]
    ku_m, kv_m = ki * dx_m, -kj * dy_m
    kernels = []
    for a in np.linspace(0.0, math.pi, n_ori, endpoint=False):
        u_k, v_k = ku_m * math.cos(a) + kv_m * math.sin(a), -ku_m * math.sin(a) + kv_m * math.cos(a)
        g = np.exp(-0.5 * ((u_k / (pitch_m * 1.25)) ** 2 + (v_k / (pitch_m * 0.48)) ** 2)) * np.cos(
            2.0 * math.pi * v_k / pitch_m
        )
        kernels.append(g - g.mean())

    ori_f = (theta % math.pi) / math.pi * n_ori
    i0, w1 = np.floor(ori_f).astype(int) % n_ori, ori_f - np.floor(ori_f)
    i1, (iy, ix) = (i0 + 1) % n_ori, np.ogrid[:nx, :ny]
    rng = np.random.default_rng(11)
    field = rng.standard_normal((nx, ny))
    for _ in range(6):
        bank = np.stack([fftconvolve(field, kern, mode="same") for kern in kernels], axis=0)
        field = np.tanh(((1.0 - w1) * bank[i0, iy, ix] + w1 * bank[i1, iy, ix]) / (np.std(field) + 1e-8) * 1.45)

    ridges = (0.5 + 0.5 * np.tanh(field * 2.3)) * (
        1.0 - 0.10 * np.clip(gaussian_filter(rng.standard_normal((nx, ny)), sigma=0.9), 0.0, 1.0)
    )
    # Tapered egg-shaped upright silhouette + gentle transverse conforming cradle matching robot fingerpad curvature.
    r2 = (u_m / a_u) ** 2 + (v_m / (a_v * (1.0 - 0.16 * np.clip(u_m / a_u, -1.0, 1.0)))) ** 2
    crease = 1.0 - 0.42 * np.exp(-0.5 * ((u_m + 0.76 * a_u) / 0.00038) ** 2)
    h_fp = gaussian_filter(np.clip(1.0 - r2, 0.0, 1.0) ** 0.30 * crease * (0.00030 + 0.00095 * ridges), sigma=0.35)
    cup_x = 0.0029 * np.clip((np.abs(x_m) / 0.0065) ** 2.15, 0.0, 1.45)
    z_out = -(h_fp + np.clip(1.0 - r2, 0.0, 1.0) ** 0.35 * cup_x)

    # Watertight solid slab from top relief surface z_out to flat backing z=2.6 mm.
    n_top = nx * ny
    verts = np.vstack(
        (
            np.stack((x_m, y_m, z_out), -1).reshape(-1, 3),
            np.stack((x_m, y_m, np.full_like(z_out, 0.0026)), -1).reshape(-1, 3),
        )
    )
    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    t00, t01, t10, t11 = ii * ny + jj, ii * ny + jj + 1, (ii + 1) * ny + jj, (ii + 1) * ny + jj + 1
    faces = [
        np.stack((t00, t10, t11), -1).reshape(-1, 3),
        np.stack((t00, t11, t01), -1).reshape(-1, 3),
        np.stack((t00 + n_top, t11 + n_top, t10 + n_top), -1).reshape(-1, 3),
        np.stack((t00 + n_top, t01 + n_top, t11 + n_top), -1).reshape(-1, 3),
    ]
    j_e, i_e = np.arange(ny - 1), np.arange(nx - 1)
    for a0, a1, flip in (
        (j_e, j_e + 1, False),
        ((nx - 1) * ny + j_e, (nx - 1) * ny + j_e + 1, True),
        (i_e * ny, (i_e + 1) * ny, True),
        (i_e * ny + (ny - 1), (i_e + 1) * ny + (ny - 1), False),
    ):
        for tri in (np.stack((a0, a1, a1 + n_top), -1), np.stack((a0, a1 + n_top, a0 + n_top), -1)):
            faces.append(tri[:, ::-1] if flip else tri)
    mesh = trimesh.Trimesh(vertices=verts, faces=np.concatenate(faces), process=True)
    mesh.fix_normals()
    return mesh


def _build_hri_ring() -> trimesh.Trimesh:
    """Ring 4 (Human-Robot Interaction): wrist bed for pulse (0 deg) & recessed seat for fingerprint (180 deg)."""
    r_base = DRUM_RING_RADIUS_M - 0.00215
    xs, th, x_grid, th_grid, _ = _ring_grid(r_base, nx=129, nt=960)
    # Subtle anatomical tendon flanks on the pulse half (theta near +pi/2); recessed pocket around 180 deg (3*pi/2).
    in_wrist = th_grid < math.pi
    tendons = 0.00020 * np.exp(-0.5 * ((np.abs(x_grid) - 0.0060) / 0.0014) ** 2)
    d_fp = np.abs(((th_grid - 1.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
    fp_recess = -0.00055 * np.exp(-0.5 * (d_fp / 0.24) ** 2)
    height = np.where(in_wrist, tendons, fp_recess)
    return _finish_ring(xs, th, r_base + height)


@dataclass(frozen=True)
class RingSpec:
    """Declarative specification of one application ring on the horizontal tactile drum."""

    name: str
    color: tuple[float, float, float]
    mesh_fn: Callable[[], trimesh.Trimesh]


RING_SPECS: tuple[RingSpec, ...] = (
    RingSpec("Pattern decoding", (0.46, 0.72, 0.00), _build_pattern_decoding_ring),
    RingSpec("Holes & gaps", (0.20, 0.50, 0.85), _build_holes_gaps_ring),
    RingSpec("Precision assembly", (0.88, 0.36, 0.48), _build_assembly_ring),
    RingSpec("Surface textures", (0.85, 0.62, 0.20), _build_surface_textures_ring),
    RingSpec("Human-Robot Interaction", (0.58, 0.38, 0.82), _build_hri_ring),
)


def _ring_axial_centers_m() -> tuple[float, ...]:
    """Ring centres along drum local X [m] (symmetric about 0, index 0 at +X / -Y_world)."""
    return tuple((0.5 * (len(RING_SPECS) - 1) - k) * DRUM_RING_PITCH_M for k in range(len(RING_SPECS)))


def _build_drum_core_trimesh() -> trimesh.Trimesh:
    """Central shaft, divider collars, and flared end-caps supporting all rings."""
    centers = _ring_axial_centers_m()
    half_len = abs(centers[0]) + DRUM_RING_HALF_H_M + 0.018
    xs = np.linspace(-half_len, half_len, 241)
    th = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    r = np.full((len(xs), len(th)), 0.020)
    flutes = 0.0008 * (0.5 + 0.5 * np.cos(12.0 * th))[None, :]
    end_start = abs(centers[0]) + DRUM_RING_HALF_H_M + 0.003
    t_end = np.clip((np.abs(xs)[:, None] - end_start) / 0.015, 0.0, 1.0)
    r = np.where(np.abs(xs)[:, None] > end_start, 0.032 + 0.009 * t_end + flutes * t_end, r)
    for c0, c1 in zip(centers[:-1], centers[1:], strict=True):
        r = np.where(np.abs(xs[:, None] - 0.5 * (c0 + c1)) <= 0.0018, 0.033, r)
    r[[0, -1], :] -= 0.001
    return _polar_solid_mesh(xs, th, r)


def _spawn_fixed_tactile_drum(
    prim_path: str,
    spawn_cfg: TactileDrumSpawnerCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the welded horizontal tactile drum with N independently spinning revolute rings."""
    stage = sim_utils.utils.get_current_stage()
    sim_utils.utils.create_prim(
        prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage
    )
    base_col = [
        UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=0.0, contact_gap=HYDRO_GAP),
    ]

    def _sdf(res: int, band: float = 0.005) -> NewtonSDFCollisionCfg:
        return NewtonSDFCollisionCfg(
            sdf_max_resolution=res,
            sdf_narrow_band_inner=-band,
            sdf_narrow_band_outer=band,
            sdf_padding=band,
            hydroelastic_enabled=True,
            hydroelastic_stiffness=DRUM_KH,
        )

    rigid_sdf = _sdf(spawn_cfg.sdf_resolution)
    material = UsdPhysicsRigidBodyMaterialCfg(static_friction=0.12, dynamic_friction=0.12)

    def _spawn_part(path, mesh, colour, mass, pos=None, sdf=None, *, roughness=0.28, metallic=0.45):
        part_cfg = MeshCfg(
            collision_props=base_col,
            mesh_collision_props=rigid_sdf if sdf is None else sdf,
            physics_material=material,
            mass_props=sim_utils.MassCfg(mass=mass),
            rigid_props=UsdPhysicsRigidBodyCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour, roughness=roughness, metallic=metallic),
        )
        return _spawn_mesh_geom_from_mesh(path, part_cfg, mesh, translation=pos, stage=stage)

    def _joint(cls, name, body0, body1, pos0, axis=None, limits=None):
        j = cls.Define(stage, f"{prim_path}/joints/{name}")
        j.CreateBody0Rel().SetTargets([body0])
        j.CreateBody1Rel().SetTargets([body1])
        j.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) for v in pos0)))
        j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        if axis is not None:
            j.CreateAxisAttr(axis)
        if limits is not None:
            j.CreateLowerLimitAttr(limits[0])
            j.CreateUpperLimitAttr(limits[1])

    core_path = f"{prim_path}/core_base"
    core_prim = _spawn_part(
        core_path, _build_drum_core_trimesh(), (0.14, 0.15, 0.18), 0.5, roughness=0.25, metallic=0.72
    )
    UsdPhysics.ArticulationRootAPI.Apply(core_prim)

    centers = _ring_axial_centers_m()
    for k, (spec, x_c) in enumerate(zip(RING_SPECS, centers, strict=True)):
        ring_path = f"{prim_path}/ring_{k}"
        _spawn_part(ring_path, spec.mesh_fn(), spec.color, 0.04, pos=(x_c, 0.0, 0.0))
        _joint(UsdPhysics.RevoluteJoint, f"ring_{k}_spin", core_path, ring_path, (x_c, 0.0, 0.0), axis="X")

    # Ring 4 attachments: radially oscillating artery vessel (0 deg) and synthetic fingerprint pad (180 deg).
    artery_z0, fp_z0 = DRUM_RING_RADIUS_M - 0.00385, -(DRUM_RING_RADIUS_M - 0.00230)
    artery_path, fp_path = f"{prim_path}/ring_4_artery", f"{prim_path}/ring_4_fingerprint"
    _spawn_part(
        artery_path,
        _build_radial_artery_mesh(),
        (0.74, 0.34, 0.56),
        0.01,
        pos=(centers[4], 0.0, artery_z0),
        sdf=_sdf(64),
    )
    _joint(
        UsdPhysics.PrismaticJoint,
        "ring_4_pulse",
        f"{prim_path}/ring_4",
        artery_path,
        (0.0, 0.0, artery_z0),
        axis="Z",
        limits=(-0.002, 0.003),
    )
    _spawn_part(
        fp_path,
        _build_fingerprint_pad_mesh(),
        RING_SPECS[4].color,
        0.01,
        pos=(centers[4], 0.0, fp_z0),
        sdf=_sdf(176, 0.004),
    )
    _joint(UsdPhysics.FixedJoint, "ring_4_fingerprint_mount", f"{prim_path}/ring_4", fp_path, (0.0, 0.0, fp_z0))

    if not apply_articulation_root_properties(core_path, [], stage=stage, fix_root_link=True):
        raise RuntimeError(f"Could not weld tactile drum core at {core_path} to the world.")
    return stage.GetPrimAtPath(prim_path)


@configclass
class TactileDrumSpawnerCfg(RigidObjectSpawnerCfg):
    """Spawner configuration for the welded horizontal tactile drum."""

    func: Callable = _spawn_fixed_tactile_drum
    sdf_resolution: int = DRUM_SDF_RESOLUTION


# ---------------------------------------------------------------------------
# Fast startup IK solver for the Flexiv Rizon 4s pointing index fingertip
# ---------------------------------------------------------------------------


class IndexFingertipIK:
    """Solves exact 7-DoF Rizon 4s arm targets placing the index fingertip pad flat over any ring and depth."""

    def __init__(self, asset_dir: Path, layouts: dict[str, np.ndarray]) -> None:
        builder = newton.ModelBuilder()
        builder.add_usd(str(asset_dir / "usd_structured" / "rizon4s_sharpa_wave.usda"), floating=False)
        self._model = builder.finalize(device="cpu")
        self._state = self._model.state()

        self._pad_body_id = next(
            i for i, lbl in enumerate(builder.body_label) if str(lbl).endswith("right_index_elastomer")
        )
        joint_map = {
            str(lbl).split("/")[-1]: int(self._model.joint_q_start.numpy()[i])
            for i, lbl in enumerate(builder.joint_label)
            if "/" in str(lbl)
        }
        self._arm_q_idx = [joint_map[f"joint{k}"] for k in range(1, 8)]
        self._lo = self._model.joint_limit_lower.numpy()[self._arm_q_idx]
        self._hi = self._model.joint_limit_upper.numpy()[self._arm_q_idx]
        self._q_base = self._model.joint_q.numpy().copy()
        for name, val in POINTING_HAND_RAD.items():
            self._q_base[joint_map[name]] = val

        # Centre & tangent frame of the flat palmar face of right_index_elastomer (c=120..210).
        grid_pts = np.full((MAP_SIZE, MAP_SIZE, 3), np.nan, dtype=np.float64)
        grid_nrm = np.full((MAP_SIZE, MAP_SIZE, 3), np.nan, dtype=np.float64)
        grid_pts[layouts["finger_mask"]] = layouts["finger_points"]
        grid_nrm[layouts["finger_mask"]] = layouts["finger_normals"]
        r0, c0 = 120, 165
        self._pad_center_local = grid_pts[r0, c0].copy()
        n_local = grid_nrm[r0, c0] / np.linalg.norm(grid_nrm[r0, c0])
        col_local = grid_pts[r0, c0 + 15] - grid_pts[r0, c0 - 15]
        col_local = col_local - np.dot(col_local, n_local) * n_local
        col_local /= np.linalg.norm(col_local)
        R_pad_in_body = np.column_stack([col_local, np.cross(n_local, col_local), n_local])
        # Map (col_local, row_local, n_local) -> (-X_world, +Y_world, -Z_world) so pad lies flat on drum top.
        self._R_body_target = Rotation.from_matrix(np.diag([-1.0, 1.0, -1.0]) @ R_pad_in_body.T)
        self._q_seed = np.radians([0.0, 20.0, 0.0, 100.0, 0.0, 60.0, 0.0])

        # Pre-solve hover (+8 mm) and deep press (-4 mm) per ring; linear interpolation stays flat within <0.05 mm.
        z_top = float(DRUM_CENTER_W[2] + DRUM_RING_RADIUS_M)
        self._ring_hover_q: list[np.ndarray] = []
        self._ring_press_q: list[np.ndarray] = []
        for x_c in _ring_axial_centers_m():
            y_ring = float(DRUM_CENTER_W[1] - x_c)
            q_hover = self._solve_one(np.array([DRUM_CENTER_W[0], y_ring, z_top + HOVER_CLEARANCE_MM * 1e-3]))
            self._q_seed = q_hover
            self._ring_hover_q.append(q_hover)
            self._ring_press_q.append(
                self._solve_one(np.array([DRUM_CENTER_W[0], y_ring, z_top - PRESS_MAX_MM * 1e-3]))
            )

    def _eval_pad(self, q_arm: np.ndarray) -> tuple[np.ndarray, Rotation]:
        q = self._q_base.copy()
        q[self._arm_q_idx] = q_arm
        self._state.joint_q.assign(q)
        newton.eval_fk(self._model, self._state.joint_q, self._state.joint_qd, self._state)
        tf = self._state.body_q.numpy()[self._pad_body_id]
        R = Rotation.from_quat(tf[3:])
        return tf[:3] + R.apply(self._pad_center_local), R

    def _solve_one(self, target_pad_pos_w: np.ndarray) -> np.ndarray:
        lo_b, hi_b = self._lo + 0.06, self._hi - 0.06
        q_pref = np.clip(self._q_seed, lo_b + 1e-3, hi_b - 1e-3)

        def _res(q_arm: np.ndarray, reg: float) -> np.ndarray:
            pos, R = self._eval_pad(q_arm)
            err = np.concatenate([(pos - target_pad_pos_w) * 60.0, (self._R_body_target * R.inv()).as_rotvec() * 6.0])
            return np.concatenate([err, (q_arm - q_pref) * reg]) if reg > 0.0 else err

        sol = least_squares(lambda q: _res(q, 0.02), q_pref, bounds=(lo_b, hi_b), diff_step=1e-4)
        sol = least_squares(lambda q: _res(q, 0.0), sol.x, bounds=(lo_b, hi_b), diff_step=1e-4)
        return sol.x.astype(np.float64)

    def arm_target_rad(self, ring_idx: int, press_mm: float) -> np.ndarray:
        """Return 7-DoF arm joint targets [rad] for ``ring_idx`` at ``press_mm`` (negative = hover)."""
        alpha = float(np.clip((press_mm + HOVER_CLEARANCE_MM) / (HOVER_CLEARANCE_MM + PRESS_MAX_MM), 0.0, 1.0))
        return (1.0 - alpha) * self._ring_hover_q[ring_idx] + alpha * self._ring_press_q[ring_idx]


# ---------------------------------------------------------------------------
# Robot, scene, and pre-baked hydroelastic pad attachment
# ---------------------------------------------------------------------------


def _make_robot_cfg(asset_dir: Path, init_arm_rad: np.ndarray) -> ArticulationCfg:
    """Build the Flexiv Rizon 4s + Sharpa Wave articulation config in pointing posture (critically damped zeta=1.0)."""
    init_joints = {**{f"joint{i + 1}": float(val) for i, val in enumerate(init_arm_rad)}, **POINTING_HAND_RAD}

    def _act(
        expr: str, eff: float, vel: float, kp: float, kd: dict[str, float], arm: float = 0.0
    ) -> ImplicitActuatorCfg:
        return ImplicitActuatorCfg(
            joint_names_expr=[expr],
            joint_effort_limit=eff,
            joint_velocity_limit=vel,
            stiffness=kp,
            damping=kd,
            armature=arm,
        )

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset_dir / "usd_structured" / "rizon4s_sharpa_wave.usda")),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joints),
        actuators={
            "shoulder": _act("joint[1-2]", 123.0, 2.094, 6000.0, {"joint1": 284.6, "joint2": 470.2}),
            "elbow": _act("joint[3-4]", 64.0, 2.443, 4200.0, {"joint3": 159.4, "joint4": 220.8}),
            "wrist": _act("joint[5-7]", 39.0, 4.887, 1800.0, {"joint5": 44.5, "joint6": 44.0, "joint7": 31.1}),
            "index_finger": _act(
                "right_index_.*",
                3.3,
                6.0,
                96.0,
                {"right_index_MCP_.*": 0.37, "right_index_PIP": 0.29, "right_index_DIP": 0.28},
                2.0e-4,
            ),
            "other_digits": _act(
                "right_(?:thumb|middle|ring|pinky)_.*",
                3.3,
                6.0,
                48.0,
                {
                    "right_thumb_CMC_FE": 0.33,
                    "right_thumb_CMC_AA": 0.39,
                    "right_thumb_MCP_.*": 0.21,
                    "right_thumb_IP": 0.20,
                    "right_(?:middle|ring|pinky)_MCP_.*": 0.26,
                    "right_(?:middle|ring|pinky)_(?:PIP|DIP|CMC)": 0.20,
                },
                2.0e-4,
            ),
        },
    )


def _make_world_builder_hook(pads_dir: Path):
    """Attach the pre-baked hydroelastic index pad SDF and isolate tactile collision pairs."""
    with np.load(pads_dir / "4f_mesh.npz") as data:
        vertices, faces = data["vertices"], data["faces"]
    finger_pad_mesh = newton.Mesh(
        vertices, faces.ravel(), compute_inertia=False, sdf=newton.SDF.create_from_file(pads_dir / "4f.newton_sdf.npz")
    )

    def _configure_world(
        builder: newton.ModelBuilder, world_idx: int, env_position: np.ndarray, env_rotation: np.ndarray
    ) -> None:
        del env_position, env_rotation
        world = builder.current_world
        pad_cfg = newton.ModelBuilder.ShapeConfig(
            is_hydroelastic=True,
            kh=PAD_KH,
            margin=0.0,
            gap=HYDRO_GAP,
            density=0.0,
            is_visible=False,
            collision_group=_TACTILE_GROUP,
            mu=0.12,
        )

        # Route drum surfaces into _TACTILE_GROUP; keep non-pad robot colliders in _ROBOT_GROUP.
        drum_shapes: list[int] = []
        for shape_idx, label in enumerate(builder.shape_label):
            if builder.shape_world[shape_idx] != world:
                continue
            label_str = str(label)
            if "/Robot/" in label_str:
                if "right_index_elastomer" in label_str and "elastomer_HB1" in label_str:
                    builder.shape_flags[shape_idx] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)
                else:
                    builder.shape_collision_group[shape_idx] = _ROBOT_GROUP
            elif "/Drum/" in label_str:
                builder.shape_collision_group[shape_idx] = _TACTILE_GROUP
                drum_shapes.append(shape_idx)

        # Disable self-collisions among drum parts (core and rings).
        for i, s0 in enumerate(drum_shapes):
            for s1 in drum_shapes[i + 1 :]:
                builder.add_shape_collision_filter_pair(s0, s1)

        (body_idx,) = [
            i
            for i, lbl in enumerate(builder.body_label)
            if builder.body_world[i] == world and str(lbl).endswith("right_index_elastomer")
        ]
        pad_shape_idx = builder.add_shape_mesh(
            body=body_idx,
            mesh=finger_pad_mesh,
            cfg=pad_cfg,
            label=f"/World/envs/env_{world_idx}/Robot/right_index_elastomer/index_pad",
        )

        # Apply the soft hydroelastic solimp override only to the tactile pad and drum shapes.
        solimp_attr = builder.custom_attributes.get("mujoco:geom_solimp")
        if solimp_attr is not None:
            solimp_attr.values = solimp_attr.values or {}
            soft_solimp = solimp_attr.dtype(*HYDRO_SOLIMP)
            for idx in (pad_shape_idx, *drum_shapes):
                solimp_attr.values[idx] = soft_solimp
        priority_attr = builder.custom_attributes.get("mujoco:geom_priority")
        if priority_attr is not None:
            priority_attr.values = priority_attr.values or {}
            priority_attr.values[pad_shape_idx] = 1

    return _configure_world


def _build_scene_cfg(asset_dir: Path, layouts: dict[str, np.ndarray], init_arm_rad: np.ndarray) -> InteractiveSceneCfg:
    """Build the InteractiveSceneCfg with the horizontal 5-ring drum, pointing robot, and index TactileSensor."""

    @configclass
    class TactileDrumSceneCfg(InteractiveSceneCfg):
        ground: AssetBaseCfg = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=sim_utils.GroundPlaneCfg(color=(0.04, 0.05, 0.07)),
        )
        robot: ArticulationCfg = _make_robot_cfg(asset_dir, init_arm_rad)
        drum: ArticulationCfg = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Drum",
            spawn=TactileDrumSpawnerCfg(sdf_resolution=DRUM_SDF_RESOLUTION),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(float(v) for v in DRUM_CENTER_W),
                rot=DRUM_QUAT_XYZW,
                joint_pos={".*": 0.0},
                joint_vel={".*": 0.0},
            ),
            actuators={
                "ring_spin": ImplicitActuatorCfg(
                    joint_names_expr=["ring_.*_spin"],
                    stiffness=25.0,
                    damping=0.8,
                    armature=0.002,
                    joint_effort_limit=10.0,
                    joint_velocity_limit=20.0,
                ),
                "artery_pulse": ImplicitActuatorCfg(
                    joint_names_expr=["ring_4_pulse"],
                    stiffness=25000.0,
                    damping=120.0,
                    armature=0.05,
                    joint_effort_limit=200.0,
                    joint_velocity_limit=2.0,
                ),
            },
        )
        tactile_index: TactileSensorCfg = TactileSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/right_index_elastomer/index_pad",
            filter_shape_prim_expr=[
                f"{{ENV_REGEX_NS}}/Drum/ring_[0-{len(RING_SPECS) - 1}]/geometry/mesh",
                "{ENV_REGEX_NS}/Drum/ring_4_artery/geometry/mesh",
                "{ENV_REGEX_NS}/Drum/ring_4_fingerprint/geometry/mesh",
            ],
            taxel_points=layouts["finger_points"],
            taxel_normals=layouts["finger_normals"],
            reference_search=REFERENCE_SEARCH,
            grid_shape=(MAP_SIZE, MAP_SIZE),
            grid_mask=layouts["finger_mask"],
            pool_size=args_cli.pool_size,
        )

    return TactileDrumSceneCfg(num_envs=1, env_spacing=2.0)


# ---------------------------------------------------------------------------
# Tactile visualization & interactive controller
# ---------------------------------------------------------------------------


def _colorize_tactile_map(deform_m: np.ndarray, valid_map: np.ndarray, full_scale_m: float) -> Image.Image:
    """Map a ``(H, W)`` deformation depth array [m] onto the Inferno palette as a PIL RGB image."""
    x = np.clip(deform_m / full_scale_m, 0.0, 1.0) * (len(_COLOR_STOPS) - 1)
    low = np.minimum(x.astype(np.int32), len(_COLOR_STOPS) - 2)
    t = (x - low.astype(np.float32))[..., None]
    rgb = np.where(valid_map[..., None], _COLOR_STOPS[low] * (1.0 - t) + _COLOR_STOPS[low + 1] * t, _OFF_SKIN_RGB)
    return Image.fromarray(np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8))


def _render_tactile_image(deform_m: np.ndarray, valid_map: np.ndarray, full_scale_m: float, caption: str) -> np.ndarray:
    """Colorize one ``(H, W)`` deformation map [m] into a ``(H, W, 3)`` uint8 RGB image with a caption."""
    img = _colorize_tactile_map(deform_m, valid_map, full_scale_m)
    ImageDraw.Draw(img).multiline_text(
        (6, 4), caption, fill=(255, 255, 255), font=ImageFont.load_default(size=max(10, img.height // 18)), spacing=2
    )
    return np.asarray(img, dtype=np.uint8)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load DejaVu Sans when available on the host, falling back to Pillow's built-in scaled font."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for candidate in (f"/usr/share/fonts/truetype/dejavu/{name}", name):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _build_colorbar_panel(height: int, full_scale_mm: float, width: int = 164) -> Image.Image:
    """Render a vertical Inferno depth colorbar panel matching :data:`_COLOR_STOPS` and :data:`_OFF_SKIN_RGB`."""
    bg = tuple(int(round(c * 255.0)) for c in _OFF_SKIN_RGB)
    panel = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(panel)
    font_hdr, font_tick = _load_font(20, bold=True), _load_font(20)

    bar_x0, bar_w, bar_y0, bar_y1 = 24, 30, 96, height - 44
    bar_x1, bar_h = bar_x0 + bar_w, (height - 44) - 96

    hdr = "Depth (mm)"
    tw = draw.textbbox((0, 0), hdr, font=font_hdr)[2]
    draw.text((min((width - tw) // 2, width - tw - 18), 48), hdr, fill=(240, 240, 240), font=font_hdr)

    x = np.linspace(1.0, 0.0, bar_h, dtype=np.float32) * (len(_COLOR_STOPS) - 1)
    low = np.minimum(x.astype(np.int32), len(_COLOR_STOPS) - 2)
    rgb = _COLOR_STOPS[low] * (1.0 - (x - low)[:, None]) + _COLOR_STOPS[low + 1] * (x - low)[:, None]
    grad = Image.fromarray(np.repeat(np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)[:, None, :], bar_w, axis=1))
    panel.paste(grad, (bar_x0, bar_y0))
    draw.rectangle([bar_x0 - 1, bar_y0 - 1, bar_x1, bar_y1], outline=(120, 120, 120), width=1)

    for val in np.arange(0.0, full_scale_mm + 1.0e-6, 0.2):
        y = int(round(bar_y0 + (1.0 - val / full_scale_mm) * (bar_h - 1)))
        draw.line([(bar_x1 + 1, y), (bar_x1 + 8, y)], fill=(205, 205, 205), width=2)
        tb = draw.textbbox((0, 0), f"{val:.1f}", font=font_tick)
        draw.text((bar_x1 + 14, y - (tb[3] - tb[1]) // 2 - tb[1]), f"{val:.1f}", fill=(235, 235, 235), font=font_tick)
    return panel


def _record_showcase_video(
    sim: sim_utils.SimulationContext,
    scene: InteractiveScene,
    controller: TactileDrumController,
    tactile: TactileSensor,
    gl_vis: NewtonGLVisualizer,
    full_scale_m: float,
    output_path: Path,
    max_frames: int = -1,
) -> None:
    """Record the scripted 40.5 s 5-ring showcase MP4 (NewtonGL viewport + tactile map + Inferno colorbar)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as exc:
            raise RuntimeError(
                "--video requires `ffmpeg` on PATH or the `video` extra (`uv run --extra video ...`)."
            ) from exc

    fps, out_h, left_w, right_w = int(round(1.0 / SIM_DT)), 720, 960, 720
    colorbar = _build_colorbar_panel(out_h, full_scale_m * 1.0e3)
    out_w = left_w + right_w + colorbar.width
    font_title, font_sub = _load_font(32, bold=True), _load_font(24)

    if getattr(gl_vis, "_viewer", None) is not None:
        gl_vis._viewer.show_ui = False
    output_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{out_w}x{out_h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Scripted 6-segment showcase: (ring_idx, spinning, flip_ring4, duration_s, subtitle)
    schedule = [
        (0, True, False, 4.65, None),
        (1, True, False, 5.6, None),
        (2, True, False, 10.5, None),
        (3, True, False, 10.5, None),
        (4, False, False, 5.2, "Radial pulse (72 BPM)"),
        (4, False, True, 4.1, "Fingerprint"),
    ]
    canvas, frames = Image.new("RGB", (out_w, out_h)), 0
    canvas.paste(colorbar, (left_w + right_w, 0))
    try:
        for ring_idx, spin, flip_r4, duration_s, subtitle in schedule:
            if flip_r4:
                controller.toggle_ring4_station()
            else:
                if ring_idx != controller.active_ring:
                    controller.select_ring(ring_idx)
                controller.spinning[ring_idx] = spin
            for _ in range(int(round(duration_s * fps))):
                if max_frames > 0 and frames >= max_frames:
                    break
                controller.step(SIM_DT)
                scene.write_data_to_sim()
                sim.step(render=True)
                scene.update(SIM_DT)

                gl_rgb = gl_vis.render_rgb_array()
                cur_h, cur_w = gl_rgb.shape[:2]
                crop_w = int(round(cur_h * (left_w / out_h)))
                x0 = (cur_w - crop_w) // 2
                gl_pil = Image.fromarray(gl_rgb[:, x0 : x0 + crop_w]).resize((left_w, out_h), Image.Resampling.BILINEAR)

                deform_m = tactile.data.deformation_map.torch[0, 0].cpu().numpy()
                valid_map = tactile.data.valid_map.torch[0, 0].cpu().numpy()
                tac_pil = _colorize_tactile_map(deform_m, valid_map, full_scale_m).resize(
                    (right_w, out_h), Image.Resampling.NEAREST
                )
                draw = ImageDraw.Draw(tac_pil)
                draw.text(
                    (20, 14), f"Ring {ring_idx}: {RING_SPECS[ring_idx].name}", fill=(255, 255, 255), font=font_title
                )
                if subtitle is not None:
                    draw.text((20, 56), subtitle, fill=(225, 225, 225), font=font_sub)

                canvas.paste(gl_pil, (0, 0))
                canvas.paste(tac_pil, (left_w, 0))
                assert proc.stdin is not None
                proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
                frames += 1
            if max_frames > 0 and frames >= max_frames:
                break
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr is not None else ""
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr}")
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[INFO] Saved showcase video: {output_path} ({frames / fps:.1f} s, {size_mb:.2f} MB)", flush=True)


class TactileDrumController:
    """Coordinates smooth ring-to-ring glides, finger press depth, and drum ring spinning."""

    def __init__(
        self,
        robot: Articulation,
        drum: Articulation,
        ik: IndexFingertipIK,
        *,
        start_ring: int,
        start_press_mm: float,
        ring_speed_deg_s: float,
        spin_on_start: bool,
    ) -> None:
        self._robot, self._drum, self._ik = robot, drum, ik
        self._arm_ids = [list(robot.joint_names).index(f"joint{k}") for k in range(1, 8)]
        self._ring_ids = [drum.joint_names.index(f"ring_{k}_spin") for k in range(len(RING_SPECS))]
        self._pulse_id = [drum.joint_names.index("ring_4_pulse")]
        self._hand_default = robot.data.default_joint_pos.torch[0].cpu().numpy().copy()

        self.active_ring = self._transit_from_ring = self._transit_to_ring = start_ring
        self.press_mm = float(np.clip(start_press_mm, PRESS_MIN_MM, PRESS_MAX_MM))
        self.ring_speed_deg_s = ring_speed_deg_s
        self.pulse_bpm = 72.0
        self.reverse = False
        # Ring 4 starts stationary at angle=0 so the fingertip feels the radial artery pulse in place.
        self.spinning = [spin_on_start and k != 4 for k in range(len(RING_SPECS))]

        self._ring_targets = drum.data.joint_pos.torch[:, self._ring_ids].clone()
        self._pulse_target = torch.zeros((1, 1), dtype=torch.float32, device=drum.device)
        self._pulse_time_s = 0.0
        self._transit_t = 1.0
        self._ring4_flip_t = 1.0
        self._ring4_flip_from = 0.0
        self._ring4_flip_to = 0.0
        self._key_latch: dict[str, bool] = {}

    def select_ring(self, ring_idx: int) -> None:
        """Smoothly lift, glide over, and lower onto ``ring_idx``."""
        ring_idx = int(np.clip(ring_idx, 0, len(RING_SPECS) - 1))
        if ring_idx != self._transit_to_ring:
            self._ring4_flip_t = 1.0
            self._transit_from_ring, self._transit_to_ring, self._transit_t = self.active_ring, ring_idx, 0.0

    def ring4_on_fingerprint(self) -> bool:
        """Return ``True`` when Ring 4 is closer to the fingerprint side (180 deg) than the pulse side (0 deg)."""
        angle = float(self._ring_targets[0, 4].item()) % (2.0 * math.pi)
        return abs(angle - math.pi) < 0.5 * math.pi

    def toggle_ring4_station(self) -> None:
        """Smoothly lift, flip Ring 4 between Radial Pulse (0 deg) and Fingerprint (180 deg), and lower back down."""
        self.spinning[4] = False
        cur = float(self._drum.data.joint_pos.torch[0, self._ring_ids[4]].item())
        target_mod = 0.0 if self.ring4_on_fingerprint() else math.pi
        delta = ((target_mod - cur + math.pi) % (2.0 * math.pi)) - math.pi
        self._ring4_flip_from = cur
        self._ring4_flip_to = cur + delta
        self._ring4_flip_t = 0.0

    def _edge_pressed(self, vis: NewtonGLVisualizer, key: str) -> bool:
        down = vis.is_key_down(key)
        was = self._key_latch.get(key, False)
        self._key_latch[key] = down
        return down and not was

    def _set_ring_spin(self, ring_idx: int, active: bool) -> None:
        if not active:
            self._ring_targets[:, ring_idx] = self._drum.data.joint_pos.torch[:, self._ring_ids[ring_idx]]
        self.spinning[ring_idx] = active

    def apply_arm_target(self, q_arm: np.ndarray) -> None:
        """Send 7-DoF arm joint targets while holding the default pointing hand posture."""
        full_target = self._hand_default.copy()
        full_target[self._arm_ids] = q_arm
        target_t = torch.as_tensor(full_target, dtype=torch.float32, device=self._robot.device).unsqueeze(0)
        self._robot.actuators.target_command.set_position_index(value=target_t)

    def poll_keyboard(self, vis: NewtonGLVisualizer, dt: float) -> None:
        """Handle ring selection, press depth, and spin toggles from the Newton GL window."""
        for idx in range(len(RING_SPECS)):
            if self._edge_pressed(vis, str(idx + 1)):
                self.select_ring(idx)
        if self._edge_pressed(vis, "right"):
            self.select_ring((self._transit_to_ring + 1) % len(RING_SPECS))
        if self._edge_pressed(vis, "left"):
            self.select_ring((self._transit_to_ring - 1) % len(RING_SPECS))
        if self._edge_pressed(vis, "s"):
            self._set_ring_spin(self.active_ring, not self.spinning[self.active_ring])
        if self._edge_pressed(vis, "a"):
            target = not any(self.spinning)
            for k in range(len(RING_SPECS)):
                self._set_ring_spin(k, target)
        if self._edge_pressed(vis, "r"):
            self.press_mm = DEFAULT_PRESS_MM

        delta = (
            (float(vis.is_key_down("down")) - float(vis.is_key_down("up")))
            * (1.5 if vis.is_key_down("shift") else 6.0)
            * dt
        )
        if delta != 0.0:
            self.press_mm = float(np.clip(self.press_mm + delta, PRESS_MIN_MM, PRESS_MAX_MM))

    def _lift_move_lower(self, u: float, r0: int, r1: int, on_mid: Callable[[float], None] | None = None) -> np.ndarray:
        if u < 0.25:
            s = u / 0.25
            return self._ik.arm_target_rad(r0, (1.0 - s) * self.press_mm - s * HOVER_CLEARANCE_MM)
        if u < 0.75:
            s = 0.5 - 0.5 * math.cos(math.pi * (u - 0.25) / 0.50)
            if on_mid is not None:
                on_mid(s)
            return (1.0 - s) * self._ik.arm_target_rad(r0, -HOVER_CLEARANCE_MM) + s * self._ik.arm_target_rad(
                r1, -HOVER_CLEARANCE_MM
            )
        self.active_ring = r1
        if on_mid is not None:
            on_mid(1.0)
        s = (u - 0.75) / 0.25
        return self._ik.arm_target_rad(r1, -(1.0 - s) * HOVER_CLEARANCE_MM + s * self.press_mm)

    def step(self, dt: float) -> None:
        """Advance ring-transit interpolation, send arm/hand targets, and spin active drum rings."""
        if self._transit_t < 1.0:
            self._transit_t = min(1.0, self._transit_t + dt / TRANSIT_DURATION_S)
            q_arm = self._lift_move_lower(self._transit_t, self._transit_from_ring, self._transit_to_ring)
        elif self._ring4_flip_t < 1.0 and self.active_ring == 4:
            self._ring4_flip_t = min(1.0, self._ring4_flip_t + dt / 1.1)
            q_arm = self._lift_move_lower(
                self._ring4_flip_t,
                4,
                4,
                lambda s: self._ring_targets.__setitem__(
                    (slice(None), 4), (1.0 - s) * self._ring4_flip_from + s * self._ring4_flip_to
                ),
            )
        else:
            self.active_ring = self._transit_to_ring
            q_arm = self._ik.arm_target_rad(self.active_ring, self.press_mm)

        self.apply_arm_target(q_arm)

        # Negative theta scrolls Ring 0's embossed text right-to-left in natural reading order.
        step_rad = (1.0 if self.reverse else -1.0) * math.radians(self.ring_speed_deg_s) * dt
        for k, active in enumerate(self.spinning):
            if active:
                self._ring_targets[:, k] += step_rad
        self._drum.actuators.target_command.set_position_index(value=self._ring_targets, joint_ids=self._ring_ids)

        self._pulse_time_s += dt
        self._pulse_target[0, 0] = _radial_pulse_displacement_m(self._pulse_time_s, self.pulse_bpm)
        self._drum.actuators.target_command.set_position_index(value=self._pulse_target, joint_ids=self._pulse_id)

    def draw_ui(self, imgui, peak_mm: float, full_scale_m: float) -> None:
        """Render application switcher, press-depth slider, and drum controls in the ImGui sidebar."""
        imgui.text(f"Active ring: {self.active_ring} - {RING_SPECS[self.active_ring].name}")
        imgui.text(f"Index peak depth: {peak_mm:5.2f} mm  (scale {full_scale_m * 1e3:.1f} mm)")
        imgui.separator()

        imgui.text("Select application (keys 1-5 or left/right):")
        for k, spec in enumerate(RING_SPECS):
            if imgui.button(f"{'> ' if k == self._transit_to_ring else '  '}{k + 1}: {spec.name}##sel_ring_{k}"):
                self.select_ring(k)
        if self.active_ring == 4:
            btn_label = "Show Radial Pulse (0 deg)" if self.ring4_on_fingerprint() else "Show Fingerprint (180 deg)"
            if imgui.button(f"{btn_label}##ring4_toggle"):
                self.toggle_ring4_station()

        imgui.separator()
        _, self.press_mm = imgui.slider_float(
            "Press depth [mm] (up/down)", float(self.press_mm), PRESS_MIN_MM, PRESS_MAX_MM
        )
        for i, (label, depth) in enumerate((("Hover (-6 mm)", -6.0), ("Gentle (2.0 mm)", 2.0), ("Firm (3.2 mm)", 3.2))):
            if i > 0:
                imgui.same_line()
            if imgui.button(label):
                self.press_mm = depth

        imgui.separator()
        imgui.text("Drum spin (s: active, a: all)")
        angles_deg = torch.rad2deg(self._drum.data.joint_pos.torch[0, self._ring_ids]).tolist()
        for k, spec in enumerate(RING_SPECS):
            if imgui.button(f"{'Stop' if self.spinning[k] else 'Spin'} #{k}##spin_{k}"):
                self._set_ring_spin(k, not self.spinning[k])
            imgui.same_line()
            imgui.text(f"{spec.name} ({angles_deg[k] % 360.0:5.0f} deg)")
        for i, (label, state) in enumerate((("Spin all", True), ("Stop all", False))):
            if i > 0:
                imgui.same_line()
            if imgui.button(label):
                for k in range(len(RING_SPECS)):
                    self._set_ring_spin(k, state)
        _, self.ring_speed_deg_s = imgui.slider_float("Ring speed [deg/s]", float(self.ring_speed_deg_s), 5.0, 180.0)
        _, self.pulse_bpm = imgui.slider_float("Ring 4 pulse [BPM]", float(self.pulse_bpm), 40.0, 140.0)
        _, self.reverse = imgui.checkbox("Reverse spin", self.reverse)


class HydroelasticTuner:
    """Live runtime controls for hydroelastic stiffness ratio (``drum_kh / pad_kh``) and drum SDF resolution.

    Updates ``model.shape_material_kh`` and swaps lazily cached per-preset ``TextureSDFData`` descriptors
    in-place across ``model``, ``HydroelasticSDF``, and ``SensorTactile`` without reallocating GPU buffers,
    keeping CUDA graph replay intact.
    """

    def __init__(self, sim: sim_utils.SimulationContext, tactile: TactileSensor) -> None:
        backend = sim.backend_manager.backend
        self._model = backend.model
        self._hydro = backend.collision_pipeline.hydroelastic_sdf
        self._sensor = tactile.tactile_view
        self.kh_ratio: float = DRUM_KH / PAD_KH
        self.sdf_res: int = SDF_RES_PRESETS[-1]

        specs: dict[str, tuple[int, Callable[[], trimesh.Trimesh], float, int]] = {
            f"ring_{k}": (k, spec.mesh_fn, 0.005, SDF_RES_PRESETS[-1]) for k, spec in enumerate(RING_SPECS)
        }
        specs["ring_4_artery"] = (4, _build_radial_artery_mesh, 0.004, 96)
        specs["ring_4_fingerprint"] = (4, _build_fingerprint_pad_mesh, 0.004, 176)

        sdf_indices = self._model._shape_sdf_index.numpy()
        self._parts: dict[str, tuple[int, int, int, Callable[[], trimesh.Trimesh], float, int]] = {}
        self._meshes: dict[str, trimesh.Trimesh] = {}
        self._sdf_cache: dict[tuple[str, int], tuple[wp.array, object, object, object, object, float]] = {}
        self._applied_res: dict[str, int] = {}

        for shape_idx, label in enumerate(self._model.shape_label):
            if "/Drum/" not in label:
                continue
            part = label.split("/Drum/", 1)[1].split("/", 1)[0]
            if part not in specs:
                continue
            ring_idx, mesh_fn, band, default_res = specs[part]
            sdf_idx = int(sdf_indices[shape_idx])
            self._parts[part] = (ring_idx, shape_idx, sdf_idx, mesh_fn, band, default_res)
            self._applied_res[part] = SDF_RES_PRESETS[-1]
            # Snapshot startup (highest-resolution) SDF entry so restoring 192 is instant and exact.
            snap = wp.empty(1, dtype=TextureSDFData, device=self._model.device)
            wp.copy(snap, self._model._texture_sdf_data, dest_offset=0, src_offset=sdf_idx, count=1)
            voxel_mm = float(np.max(snap.numpy()[0]["voxel_size"]) * 1.0e3)
            self._sdf_cache[(part, SDF_RES_PRESETS[-1])] = (
                snap,
                self._model._texture_sdf_coarse_textures[sdf_idx],
                self._model._texture_sdf_subgrid_textures[sdf_idx],
                self._model._texture_sdf_subgrid_start_slots[sdf_idx],
                None,
                voxel_mm,
            )

    def set_kh_ratio(self, ratio: float) -> None:
        """Update drum hydroelastic stiffness ``drum_kh = PAD_KH * ratio`` in-place on GPU."""
        self.kh_ratio = float(np.clip(ratio, KH_RATIO_MIN, KH_RATIO_MAX))
        val = wp.array([PAD_KH * self.kh_ratio], dtype=wp.float32, device=self._model.device)
        for _, shape_idx, *_ in self._parts.values():
            wp.copy(self._model.shape_material_kh, val, dest_offset=shape_idx, src_offset=0, count=1)

    def _get_or_build_sdf(self, part: str, preset: int) -> tuple[wp.array, object, object, object, object, float]:
        key = (part, preset)
        if key not in self._sdf_cache:
            _, _, _, mesh_fn, band, default_res = self._parts[part]
            mesh = self._meshes.setdefault(part, mesh_fn())
            nmesh = newton.Mesh(mesh.vertices, mesh.faces)
            nmesh.build_sdf(
                max_resolution=min(preset, default_res),
                narrow_band_range=(-band, band),
                margin=band,
                scale=(1.0, 1.0, 1.0),
                paired_samples=bool(self._model._sdf_texture_paired_samples),
                device=self._model.device,
            )
            td = nmesh.sdf.to_texture_kernel_data()
            arr = wp.array([td], dtype=TextureSDFData, device=self._model.device)
            voxel_mm = float(np.max(td.voxel_size) * 1.0e3)
            self._sdf_cache[key] = (
                arr,
                nmesh.sdf._coarse_texture,
                nmesh.sdf._subgrid_texture,
                td.subgrid_start_slots,
                nmesh.sdf,
                voxel_mm,
            )
        return self._sdf_cache[key]

    def sync_ring_sdf(self, ring_idx: int) -> None:
        """Ensure all drum shapes belonging to ``ring_idx`` use the selected :attr:`sdf_res` preset."""
        changed = False
        for part, (r_idx, shape_idx, sdf_idx, *_) in self._parts.items():
            if r_idx != ring_idx or self._applied_res[part] == self.sdf_res:
                continue
            arr, coarse_tex, subgrid_tex, slots, _, _ = self._get_or_build_sdf(part, self.sdf_res)
            wp.copy(self._model._texture_sdf_data, arr, dest_offset=sdf_idx, src_offset=0, count=1)
            wp.copy(self._hydro._shape_sdf_data, arr, dest_offset=shape_idx, src_offset=0, count=1)
            wp.copy(self._sensor._shape_sdf, arr, dest_offset=shape_idx, src_offset=0, count=1)
            self._model._texture_sdf_coarse_textures[sdf_idx] = coarse_tex
            self._model._texture_sdf_subgrid_textures[sdf_idx] = subgrid_tex
            self._model._texture_sdf_subgrid_start_slots[sdf_idx] = slots
            self._applied_res[part] = self.sdf_res
            changed = True
        if changed:
            wp.synchronize()

    def set_sdf_resolution(self, preset: int, active_ring: int) -> None:
        """Select a discrete SDF resolution preset and immediately swap the active ring's GPU texture SDF."""
        if preset not in SDF_RES_PRESETS:
            raise ValueError(f"Unsupported SDF resolution preset {preset}; choose from {SDF_RES_PRESETS}.")
        self.sdf_res = preset
        self.sync_ring_sdf(active_ring)

    def active_voxel_mm(self, ring_idx: int) -> float:
        """Return the current SDF voxel pitch [mm] of ``ring_idx``."""
        part = f"ring_{ring_idx}"
        entry = self._sdf_cache.get((part, self._applied_res.get(part, SDF_RES_PRESETS[-1])))
        return entry[5] if entry is not None else 0.0

    def draw_ui(self, imgui, active_ring: int) -> None:
        """Render live ``k_h`` stiffness ratio and discrete SDF resolution sliders in the ImGui sidebar."""
        imgui.separator()
        imgui.text("Hydroelastic tuning (live)")

        log_flag = getattr(getattr(imgui, "SliderFlags_", None), "logarithmic", 0)
        changed_kh, new_ratio = imgui.slider_float(
            "k_h ratio (drum/pad)", float(self.kh_ratio), KH_RATIO_MIN, KH_RATIO_MAX, "%.1f:1", log_flag
        )
        if changed_kh:
            self.set_kh_ratio(new_ratio)
        for i, preset_ratio in enumerate((1.0, 10.0, 50.0, 200.0)):
            if i > 0:
                imgui.same_line()
            if imgui.button(f"{int(preset_ratio)}:1##kh_{int(preset_ratio)}"):
                self.set_kh_ratio(preset_ratio)

        res_idx = SDF_RES_PRESETS.index(self.sdf_res)
        changed_res, new_idx = imgui.slider_int(
            "Drum SDF res",
            res_idx,
            0,
            len(SDF_RES_PRESETS) - 1,
            f"{self.sdf_res} ({self.active_voxel_mm(active_ring):.2f} mm)",
        )
        if changed_res:
            self.set_sdf_resolution(SDF_RES_PRESETS[new_idx], active_ring)
        for i, res in enumerate(SDF_RES_PRESETS):
            if i > 0:
                imgui.same_line()
            if imgui.button(f"{'> ' if res == self.sdf_res else ''}{res}##sdf_{res}"):
                self.set_sdf_resolution(res, active_ring)


def _apply_studio_lighting(gl_vis: NewtonGLVisualizer) -> None:
    """Tune Newton GL shadow frustum and hemispherical fill for dramatic dark-obsidian close-up lighting."""
    renderer = getattr(getattr(gl_vis, "_viewer", None), "renderer", None)
    if renderer is not None:
        for attr, val in (
            ("_shadow_extents", 0.50),
            ("_shadow_radius", 1.5),
            ("_diffuse_scale", 1.25),
            ("_specular_scale", 1.50),
            ("ambient_sky", (0.24, 0.27, 0.34)),
            ("ambient_ground", (0.05, 0.06, 0.09)),
            ("_exposure", 1.45),
        ):
            setattr(renderer, attr, val)


def main() -> None:
    """Run the interactive 5-ring tactile applications demo."""
    asset_dir = Path(newton.utils.download_asset(ASSET_NAME))
    with np.load(asset_dir / "pads" / "taxel_layouts.npz") as data:
        layouts = {key: data[key] for key in data.files}

    ik = IndexFingertipIK(asset_dir, layouts)
    start_ring = 0 if args_cli.video else args_cli.ring
    init_arm_rad = ik.arm_target_rad(start_ring, -HOVER_CLEARANCE_MM)

    sim_cfg = sim_utils.SimulationCfg(
        dt=SIM_DT,
        device=args_cli.device,
        visualizer_cfgs=VisualizerCfg(
            eye=(0.71, 0.0, 0.330),
            lookat=(0.55, 0.0, 0.264),
            backend=NewtonGLBackendCfg(
                enable_shadows=True,
                enable_sky=True,
                sky_upper_color=(0.03, 0.04, 0.06),
                sky_lower_color=(0.08, 0.10, 0.14),
                light_color=(1.0, 0.97, 0.92),
            ),
        ),
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                cone="elliptic",
                ls_iterations=50,
                integrator="implicitfast",
                use_mujoco_contacts=False,
                nconmax=1024,
                njmax=2400,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(
                sdf_hydroelastic_config=HydroelasticSDFCfg(output_contact_surface=args_cli.show_patch),
            ),
            num_substeps=NUM_SUBSTEPS,
            collision_decimation=1,
            use_cuda_graph=True,
        ),
    )

    with launch_simulation(sim_cfg, args_cli):
        sim = sim_utils.SimulationContext(sim_cfg)
        with newton_builder_world_hook(_make_world_builder_hook(asset_dir / "pads")):
            scene: InteractiveScene = instantiate(_build_scene_cfg(asset_dir, layouts, init_arm_rad))
            sim.reset()

        robot: Articulation = scene["robot"]
        drum: Articulation = scene["drum"]
        tactile: TactileSensor = scene["tactile_index"]
        for asset in (robot, drum):
            asset.write_joint_position_to_sim_index(position=asset.data.default_joint_pos.torch)
            asset.write_joint_velocity_to_sim_index(velocity=asset.data.default_joint_vel.torch)
        scene.reset()
        sim.forward()

        controller = TactileDrumController(
            robot,
            drum,
            ik,
            start_ring=start_ring,
            start_press_mm=args_cli.press_mm,
            ring_speed_deg_s=args_cli.ring_speed_deg_s,
            spin_on_start=False if args_cli.video else not args_cli.no_spin,
        )
        for s in range(15):
            alpha = (s + 1) / 15.0
            controller.apply_arm_target(
                ik.arm_target_rad(start_ring, -(1.0 - alpha) * HOVER_CLEARANCE_MM + alpha * args_cli.press_mm)
            )
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(SIM_DT)

        full_scale_m, latest_peak_mm, latest_img = 0.0014, 0.0, None
        gl_vis = next(
            (
                v
                for v in getattr(sim, "visualizers", ())
                if hasattr(v, "register_ui_callback") and hasattr(v, "is_key_down")
            ),
            None,
        )
        if gl_vis is not None:
            gl_vis.set_camera_keys_enabled(False)
            _apply_studio_lighting(gl_vis)
            if args_cli.show_patch and getattr(gl_vis, "_viewer", None) is not None:
                gl_vis._viewer.show_hydro_contact_surface = True

        if args_cli.video:
            if gl_vis is None or not hasattr(gl_vis, "render_rgb_array"):
                raise RuntimeError("--video requires the Newton GL visualizer (--visualizer newton).")
            _record_showcase_video(
                sim,
                scene,
                controller,
                tactile,
                gl_vis,
                full_scale_m,
                args_cli.video_path,
                max_frames=args_cli.max_steps,
            )
            return

        if gl_vis is not None:
            tuner = HydroelasticTuner(sim, tactile)

            def _ui_callback(imgui) -> None:
                controller.draw_ui(imgui, latest_peak_mm, full_scale_m)
                tuner.draw_ui(imgui, controller.active_ring)
                if latest_img is not None and getattr(gl_vis, "_viewer", None) is not None:
                    gl_vis._viewer.log_image("Index Fingertip Tactile Map", latest_img)

            gl_vis.register_ui_callback(_ui_callback, position="side")
        else:
            tuner = None

        step, cycle_steps = 0, max(1, int(round(args_cli.cycle_sec / SIM_DT)))
        next_wall = time.perf_counter() + SIM_DT
        while sim.is_running() and (args_cli.max_steps < 0 or step < args_cli.max_steps):
            if args_cli.auto_demo:
                controller.select_ring((args_cli.ring + step // cycle_steps) % len(RING_SPECS))
            elif gl_vis is not None:
                controller.poll_keyboard(gl_vis, SIM_DT)

            controller.step(SIM_DT)
            if tuner is not None:
                tuner.sync_ring_sdf(controller.active_ring)
            scene.write_data_to_sim()
            sim.step()
            step += 1
            scene.update(SIM_DT)

            deform_m = tactile.data.deformation_map.torch[0, 0].cpu().numpy()
            valid_map = tactile.data.valid_map.torch[0, 0].cpu().numpy()
            latest_peak_mm = float(np.where(valid_map, deform_m, 0.0).max() * 1.0e3)

            if gl_vis is not None or args_cli.save_tactile_png is not None:
                name = RING_SPECS[controller.active_ring].name
                caption = f"Ring {controller.active_ring}: {name}\npeak {latest_peak_mm:.2f} mm"
                latest_img = _render_tactile_image(deform_m, valid_map, full_scale_m, caption)

            if gl_vis is not None:
                rem = next_wall - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)
                next_wall = max(next_wall + SIM_DT, time.perf_counter() + SIM_DT)

            if step % args_cli.log_interval == 0:
                print(
                    f"[INFO] step={step} ring={controller.active_ring} ({RING_SPECS[controller.active_ring].name}) "
                    f"press={controller.press_mm:.1f} mm peak={latest_peak_mm:.2f} mm",
                    flush=True,
                )

        if args_cli.save_tactile_png is not None and latest_img is not None:
            args_cli.save_tactile_png.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(latest_img).save(args_cli.save_tactile_png)


if __name__ == "__main__":
    main()
