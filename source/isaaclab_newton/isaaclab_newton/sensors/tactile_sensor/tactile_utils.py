# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helpers for :class:`~isaaclab_newton.sensors.TactileSensor`: heatmaps, taxel layouts, and soft fingertip pads."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    import newton

_PATCH_WEIGHT_FLOOR: float = 1.0e-9

# Inferno-like colormap stops matching Newton's example_sensor_tactile.
_INFERNO_STOPS = np.array(
    [
        [0.00, 0.00, 0.02],
        [0.26, 0.04, 0.41],
        [0.73, 0.22, 0.33],
        [0.98, 0.55, 0.04],
        [0.99, 1.00, 0.64],
    ],
    dtype=np.float32,
)


def colorize_deformation_map(
    deformation_map: np.ndarray,
    valid_map: np.ndarray,
    *,
    full_scale_m: float = 0.0015,
    off_pad_rgb: tuple[float, float, float] = (0.16, 0.16, 0.16),
) -> np.ndarray:
    """Map a ``(H, W)`` tactile deformation depth map [m] onto an ``(H, W, 3)`` ``uint8`` RGB heatmap.

    Args:
        deformation_map: 2D array of indentation depths [m], e.g.
            ``sensor.data.deformation_map.torch[env_id, sensor_id].cpu().numpy()``.
        valid_map: 2D boolean array marking pixels that lie on the sensing pad.
        full_scale_m: Indentation depth [m] mapped to the top of the colormap. Must be positive.
        off_pad_rgb: Normalized ``(r, g, b)`` fill color in ``[0, 1]`` for off-pad pixels.

    Returns:
        Colorized ``(H, W, 3)`` ``uint8`` RGB image.
    """
    if not (math.isfinite(full_scale_m) and full_scale_m > 0.0):
        raise ValueError(f"full_scale_m must be finite and positive, got {full_scale_m}.")
    deform = np.asarray(deformation_map, dtype=np.float32)
    valid = np.asarray(valid_map, dtype=bool)
    if deform.ndim != 2 or valid.shape != deform.shape:
        raise ValueError(
            f"Expected matching 2D arrays for deformation_map and valid_map, got {deform.shape} and {valid.shape}."
        )

    scaled = np.clip(np.nan_to_num(deform, nan=0.0, posinf=full_scale_m, neginf=0.0) / full_scale_m, 0.0, 1.0)
    scaled *= len(_INFERNO_STOPS) - 1
    low = np.minimum(scaled.astype(np.int32), len(_INFERNO_STOPS) - 2)
    frac = (scaled - low.astype(np.float32))[..., None]
    cmap_rgb = _INFERNO_STOPS[low] * (1.0 - frac) + _INFERNO_STOPS[low + 1] * frac
    off_pad = np.asarray(off_pad_rgb, dtype=np.float32)
    rgb = np.where(valid[..., None], cmap_rgb, off_pad)
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


@dataclass(frozen=True)
class TaxelLayout:
    """Taxel surface positions, outward unit normals, and 2D grid mask for one sensing pad."""

    points: np.ndarray
    """Taxel positions in the sensing shape's local frame [m], shape ``(T, 3)``."""

    normals: np.ndarray
    """Outward unit normals at each taxel in the sensing shape's local frame, shape ``(T, 3)``."""

    mask: np.ndarray
    """Boolean 2D grid mask of shape ``(H, W)`` mapping ``True`` pixels in row-major order to ``points``."""

    @property
    def grid_shape(self) -> tuple[int, int]:
        """2D height and width ``(H, W)`` of :attr:`mask`."""
        return (int(self.mask.shape[0]), int(self.mask.shape[1]))


def load_taxel_layout(path: str | Path, *, prefix: str = "finger") -> TaxelLayout:
    """Load ``{prefix}_points``, ``{prefix}_normals``, and ``{prefix}_mask`` from a taxel layout ``.npz`` file.

    Args:
        path: Path to the ``.npz`` archive containing taxel arrays.
        prefix: Key prefix inside the archive (e.g. ``"finger"`` or ``"thumb"``).

    Returns:
        :class:`TaxelLayout` holding the loaded arrays.
    """
    keys = (f"{prefix}_points", f"{prefix}_normals", f"{prefix}_mask")
    with np.load(Path(path)) as data:
        missing = [k for k in keys if k not in data.files]
        if missing:
            raise KeyError(f"Taxel layout archive {path} is missing keys {missing}; found {sorted(data.files)}.")
        points = np.asarray(data[keys[0]], dtype=np.float32)
        normals = np.asarray(data[keys[1]], dtype=np.float32)
        mask = np.asarray(data[keys[2]], dtype=bool)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected {keys[0]!r} to have shape (T, 3), got {points.shape}.")
    if normals.shape != points.shape:
        raise ValueError(f"Expected {keys[1]!r} to match {keys[0]!r} shape {points.shape}, got {normals.shape}.")
    if mask.ndim != 2:
        raise ValueError(f"Expected {keys[2]!r} to be a 2D boolean mask, got shape {mask.shape}.")
    if int(mask.sum()) != len(points):
        raise ValueError(
            f"Expected {keys[2]!r} True count ({int(mask.sum())}) to equal len({keys[0]!r}) ({len(points)})."
        )
    return TaxelLayout(points=points, normals=normals, mask=mask)


def pooled_pad_cell_geometry(layout: TaxelLayout, pool_size: int) -> tuple[np.ndarray, float]:
    """Compute pooled cell centres ``(H_out * W_out, 3)`` and nominal cell area [m^2] in the pad frame.

    Args:
        layout: Loaded :class:`TaxelLayout` for one sensing pad.
        pool_size: Positive integer pooling factor evenly dividing both dimensions of ``layout.grid_shape``.

    Returns:
        Tuple ``(cell_centers, cell_area_m2)`` where ``cell_centers`` is ``float32`` of shape
        ``(H_out * W_out, 3)`` [m] and ``cell_area_m2`` is the median pooled cell area [m^2].
    """
    h, w = layout.grid_shape
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError(f"pool_size must be a positive integer, got {pool_size!r}.")
    if h % pool_size != 0 or w % pool_size != 0:
        raise ValueError(f"pool_size={pool_size} must evenly divide grid_shape={(h, w)}.")

    grid_pts = np.zeros((h, w, 3), dtype=np.float64)
    grid_pts[layout.mask] = layout.points.astype(np.float64)
    out_h, out_w = h // pool_size, w // pool_size
    blocks_pts = grid_pts.reshape(out_h, pool_size, out_w, pool_size, 3)
    blocks_cnt = layout.mask.reshape(out_h, pool_size, out_w, pool_size).sum(axis=(1, 3))
    cell_centers = np.zeros((out_h, out_w, 3), dtype=np.float32)
    valid = blocks_cnt > 0
    cell_centers[valid] = (blocks_pts.sum(axis=(1, 3))[valid] / blocks_cnt[valid, None]).astype(np.float32)

    dx = np.linalg.norm(cell_centers[:, 1:] - cell_centers[:, :-1], axis=-1)
    dy = np.linalg.norm(cell_centers[1:, :] - cell_centers[:-1, :], axis=-1)
    vdx, vdy = valid[:, 1:] & valid[:, :-1], valid[1:, :] & valid[:-1, :]
    mean_dx = float(np.median(dx[vdx])) if np.any(vdx) else 3.0e-4
    mean_dy = float(np.median(dy[vdy])) if np.any(vdy) else 3.0e-4
    return cell_centers.reshape(-1, 3), mean_dx * mean_dy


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
    if not (math.isfinite(full_scale_m) and full_scale_m > 0.0):
        raise ValueError(f"full_scale_m must be finite and positive, got {full_scale_m}.")
    if not (math.isfinite(cell_area_m2) and cell_area_m2 >= 0.0):
        raise ValueError(f"cell_area_m2 must be finite and non-negative, got {cell_area_m2}.")
    if not (math.isfinite(pad_stiffness_pa_m) and pad_stiffness_pa_m >= 0.0):
        raise ValueError(f"pad_stiffness_pa_m must be finite and non-negative, got {pad_stiffness_pa_m}.")
    if levels.ndim != 3:
        raise ValueError(f"Expected levels to have shape (N, H, W), got {tuple(levels.shape)}.")
    num_cells = int(levels.shape[1] * levels.shape[2])
    if points_local.ndim != 2 or tuple(points_local.shape) != (num_cells, 3):
        raise ValueError(
            f"Expected points_local to have shape ({num_cells}, 3) matching levels {tuple(levels.shape)}, "
            f"got {tuple(points_local.shape)}."
        )

    clean_levels = torch.nan_to_num(levels, nan=0.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    flat_levels = clean_levels.reshape(clean_levels.shape[0], num_cells)
    depth = flat_levels * full_scale_m
    total_depth = depth.sum(dim=-1)
    force = pad_stiffness_pa_m * total_depth * cell_area_m2
    fraction = (depth > 0.0).float().mean(dim=-1)
    peak = flat_levels.amax(dim=-1)

    contact = (total_depth > 0.0).unsqueeze(-1)
    weight = total_depth.unsqueeze(-1).clamp(min=_PATCH_WEIGHT_FLOOR)
    cop = torch.where(contact, (depth.unsqueeze(-1) * points_local.unsqueeze(0)).sum(dim=-2) / weight, 0.0)
    variance = (depth * (points_local.unsqueeze(0) - cop.unsqueeze(-2)).square().sum(dim=-1)).sum(
        dim=-1, keepdim=True
    ) / weight
    spread = torch.where(contact, variance.clamp(min=0.0).sqrt(), 0.0)
    return torch.cat((force.unsqueeze(-1), cop, fraction.unsqueeze(-1), peak.unsqueeze(-1), spread), dim=-1)


@dataclass(frozen=True)
class HydroelasticPadSpec:
    """Describes one soft fingertip pad to add to a robot body so a :class:`TactileSensor` can read its contacts.

    Robot USD files usually give fingertips a plain rigid collider. Tactile sensing instead needs a
    *hydroelastic* collider: a mesh paired with a signed distance field (SDF) and a stiffness ``k_h``,
    from which Newton computes a pressure field over the contact patch. Building a fine SDF at startup
    is slow, so the pad's SDF is computed once offline and saved to a file ("pre-baked"); this spec points
    at that file together with the pad mesh it was built from.

    Pass one or more specs to :func:`make_hydroelastic_pad_hook`.
    """

    body_suffix: str
    """End of the label of the robot body that carries the pad (e.g. ``"right_index_elastomer"``).

    Exactly one body per environment must match.
    """

    mesh_path: str | Path
    """Path to an ``.npz`` file holding the pad surface mesh as ``vertices`` ``(V, 3)`` [m] and ``faces`` ``(F, 3)``."""

    sdf_path: str | Path
    """Path to the SDF of :attr:`mesh_path`, saved offline and loaded with :meth:`newton.SDF.create_from_file`."""

    shape_name: str
    """Child name appended to the matched body label for the new shape (e.g. ``"index_pad"``)."""

    kh: float
    """Hydroelastic pressure gradient ``k_h`` [Pa/m]."""

    gap: float = 0.001
    """Newton contact gap [m]."""

    margin: float = 0.0
    """Newton contact margin [m]."""

    mu: float = 0.12
    """Coulomb sliding friction coefficient."""

    is_hydroelastic: bool = True
    """Whether to attach the pad as a hydroelastic collider (set ``False`` for rigid/point-contact ablations)."""

    is_visible: bool = False
    """Whether the attached collision shape is rendered in the viewer."""

    disable_shape_substring: str | None = None
    """Substring of the body's original USD collider label to switch off so it does not collide alongside the pad."""

    solref: tuple[float, float] | None = None
    """Optional ``mujoco:solref`` 2-tuple authored on the attached pad shape."""

    solref_mode: int | None = None
    """Optional ``mujoco:solref_mode`` integer authored on the attached pad shape."""

    solimp: tuple[float, float, float, float, float] | None = None
    """Optional ``mujoco:geom_solimp`` 5-tuple authored on the attached pad shape."""

    priority: int | None = None
    """Optional ``mujoco:geom_priority`` integer authored on the attached pad shape."""


def make_hydroelastic_pad_hook(
    pads: Sequence[HydroelasticPadSpec],
) -> Callable[[newton.ModelBuilder, int, np.ndarray, np.ndarray], None]:
    """Create a callback that adds hydroelastic fingertip pads to the robot in every environment.

    Isaac Lab builds the Newton physics model by adding one copy of the scene per environment (a Newton
    "world"). Shapes that are not described in USD, such as these pads, are added with a *world hook*: a
    callback that runs once per world while the model is being built. Register the returned callback around
    scene creation::

        hook = make_hydroelastic_pad_hook([HydroelasticPadSpec(...)])
        with newton_builder_world_hook(hook):
            scene = InteractiveScene(scene_cfg)
            sim.reset()

    For each spec the callback finds the matching robot body, optionally disables its original collider, and
    attaches the pad mesh with its pre-baked SDF. Meshes and SDFs are loaded once here and shared by all worlds.

    Args:
        pads: One :class:`HydroelasticPadSpec` per pad to attach.

    Returns:
        Callback for :func:`~isaaclab_newton.cloner.newton_builder_world_hook`.
    """
    import newton

    loaded: list[tuple[HydroelasticPadSpec, newton.Mesh]] = []
    for spec in pads:
        with np.load(spec.mesh_path) as data:
            vertices = data["vertices"]
            faces = data["faces"]
        mesh = newton.Mesh(
            vertices,
            faces.ravel(),
            compute_inertia=False,
            sdf=newton.SDF.create_from_file(Path(spec.sdf_path)),
        )
        loaded.append((spec, mesh))

    def _configure_world(
        builder: newton.ModelBuilder, world_idx: int, env_position: np.ndarray, env_rotation: np.ndarray
    ) -> None:
        del world_idx, env_position, env_rotation
        world = builder.current_world
        solref_attr = builder.custom_attributes.get("mujoco:solref")
        solref_mode_attr = builder.custom_attributes.get("mujoco:solref_mode")
        solimp_attr = builder.custom_attributes.get("mujoco:geom_solimp")
        priority_attr = builder.custom_attributes.get("mujoco:geom_priority")

        for spec, mesh in loaded:
            matched_bodies = [
                (i, str(lbl))
                for i, lbl in enumerate(builder.body_label)
                if builder.body_world[i] == world and str(lbl).endswith(spec.body_suffix)
            ]
            if len(matched_bodies) != 1:
                raise RuntimeError(
                    f"Expected exactly 1 body ending with {spec.body_suffix!r} in world {world}, "
                    f"found {len(matched_bodies)}."
                )
            body_idx, body_label = matched_bodies[0]

            if spec.disable_shape_substring is not None:
                for shape_idx, label in enumerate(builder.shape_label):
                    if builder.shape_body[shape_idx] == body_idx and spec.disable_shape_substring in str(label):
                        builder.shape_flags[shape_idx] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES)

            pad_shape_idx = builder.add_shape_mesh(
                body=body_idx,
                mesh=mesh,
                cfg=newton.ModelBuilder.ShapeConfig(
                    is_hydroelastic=spec.is_hydroelastic,
                    kh=spec.kh,
                    margin=spec.margin,
                    gap=spec.gap,
                    density=0.0,
                    is_visible=spec.is_visible,
                    mu=spec.mu,
                ),
                label=f"{body_label}/{spec.shape_name}",
            )
            if spec.solref is not None and solref_attr is not None:
                solref_attr.values = solref_attr.values or {}
                solref_attr.values[pad_shape_idx] = solref_attr.dtype(*spec.solref)
            if spec.solref_mode is not None and solref_mode_attr is not None:
                solref_mode_attr.values = solref_mode_attr.values or {}
                solref_mode_attr.values[pad_shape_idx] = int(spec.solref_mode)
            if spec.solimp is not None and solimp_attr is not None:
                solimp_attr.values = solimp_attr.values or {}
                solimp_attr.values[pad_shape_idx] = solimp_attr.dtype(*spec.solimp)
            if spec.priority is not None and priority_attr is not None:
                priority_attr.values = priority_attr.values or {}
                priority_attr.values[pad_shape_idx] = int(spec.priority)

    return _configure_world
