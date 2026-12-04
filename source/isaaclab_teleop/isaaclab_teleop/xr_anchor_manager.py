# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""XR anchor management for Isaac Capture-based teleoperation."""

from __future__ import annotations

import logging
import threading

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab.sim.utils.prims import create_prim as _create_prim
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.sim.utils.transforms import convert_world_pose_to_local, standardize_xform_ops

from .xr_anchor_utils import _XrAnchorPosePolicy
from .xr_cfg import XrCfg

logger = logging.getLogger(__name__)


def _xr_anchor_prim_exists(prim_path: str) -> bool:
    """Return True when ``prim_path`` is already a valid prim on the active stage.

    Used to avoid re-creating the anchor prim on every
    :class:`ExternalXrAnchor` construction in multi-replay batches (the
    replay agent rebuilds the device per run, but the prim is
    stage-scoped). Best-effort: returns ``False`` if the stage cannot
    be inspected (e.g. before stage creation) so the caller falls
    through to the create-and-warn path used historically.
    """
    try:
        stage = get_current_stage()
        if stage is None:
            return False
        return stage.GetPrimAtPath(prim_path).IsValid()
    except Exception as exc:
        logger.debug("_xr_anchor_prim_exists(%r) failed: %s", prim_path, exc)
        return False


def _create_or_update_xr_anchor(
    prim_path: str, position: tuple[float, float, float], orientation: tuple[float, float, float, float]
) -> None:
    """Apply the configured world pose to a stage-scoped XR anchor."""
    if not _xr_anchor_prim_exists(prim_path):
        _create_prim(
            prim_path,
            prim_type="Xform",
            position=np.asarray(position, dtype=np.float64),
            orientation=np.asarray(orientation, dtype=np.float64),
        )
        return
    prim = get_current_stage().GetPrimAtPath(prim_path)
    translation, rotation = convert_world_pose_to_local(tuple(position), tuple(orientation), prim.GetParent())
    if not standardize_xform_ops(prim, translation, rotation):
        raise ValueError(f"XR anchor {prim_path!r} is not transformable")


_OXR_TO_USD_ROTATION: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


class ExternalXrAnchor:
    """XR anchor of a session whose renderer and Stage belong to the application (OVXR).

    Presents the interface :class:`~isaaclab_teleop.IsaacTeleopDevice` consumes from
    :class:`ExternalXrAnchor`, without reading or configuring Kit's XRCore. A static anchor
    (``XrCfg.anchor_prim_path`` unset) keeps its configured pose. A dynamic anchor follows the
    reference prim and implements ``OvLibrariesXrSession.ExternalAnchorState``: the session host
    commits each pose together with its scene publication, and :meth:`get_world_matrix` raises
    until the current reset epoch has a committed pose.
    """

    def __init__(self, xr_cfg: XrCfg):
        """Create or refresh the stage-scoped anchor prim at its configured world pose.

        Reusing the Stage across sessions does not retain a previous session's anchor configuration.

        Args:
            xr_cfg: XR configuration specifying anchor position, rotation,
                and optional dynamic anchoring prim path.

        Raises:
            ValueError: An existing anchor prim is not transformable. Other anchor authoring
                errors also propagate, so rendering cannot continue with a pose that differs
                from tracking.
        """
        self._xr_cfg = xr_cfg
        reference_path = xr_cfg.anchor_prim_path
        self._anchor_headset_path = (
            f"{reference_path.removesuffix('/')}/XRAnchor" if reference_path is not None else "/World/XRAnchor"
        )
        # Anchors survive per-run device teardown. Reuse their paths while
        # applying this run's configuration, rather than retaining a stale pose.
        _create_or_update_xr_anchor(self._anchor_headset_path, xr_cfg.anchor_pos, xr_cfg.anchor_rot)

        self._lock = threading.RLock()
        self._policy = _XrAnchorPosePolicy(xr_cfg) if reference_path is not None else None
        self._epoch = 0
        self._error = None
        # world_T_anchor; a dynamic anchor has none until the host commits one for the epoch.
        self._world_matrix = None
        if self._policy is None:
            self._world_matrix = np.eye(4)
            self._world_matrix[:3, :3] = Rotation.from_quat(xr_cfg.anchor_rot).as_matrix()
            self._world_matrix[:3, 3] = xr_cfg.anchor_pos

    @property
    def anchor_headset_path(self) -> str:
        """The USD path of the XR anchor prim."""
        return self._anchor_headset_path

    def get_world_matrix(self) -> np.ndarray:
        """Build the combined 4x4 transform from OpenXR local space to Isaac Lab world.

        Returns:
            A (4, 4) float32 numpy array; see :meth:`ExternalXrAnchor.get_world_matrix`.

        Raises:
            RuntimeError: A dynamic anchor has no committed pose for the current reset epoch,
                or a previous anchor publication failed.
        """
        with self._lock:
            self._raise_if_failed()
            if self._world_matrix is None:
                raise RuntimeError("Dynamic XR anchor requires a committed post-reset scene pose")
            matrix = self._world_matrix.copy()
        matrix[:3, :3] = matrix[:3, :3] @ _OXR_TO_USD_ROTATION
        return matrix.astype(np.float32)

    def reset(self) -> None:
        """Start a new reset epoch; a dynamic anchor then needs a newly committed pose."""
        if self._policy is not None:
            with self._lock:
                self._epoch += 1
                self._policy.reset()
                self._world_matrix = None

    def toggle_anchor_rotation(self) -> None:
        """Toggle anchor rotation following of a dynamic anchor."""
        if self._policy is not None:
            with self._lock:
                self._policy.toggle_anchor_rotation()

    def cleanup(self) -> None:
        """Nothing to release; the anchor holds no subscriptions."""

    @property
    def external_reference_path(self) -> str | None:
        """The exact physics reference path of a dynamic anchor, or ``None`` for a static anchor."""
        return self._xr_cfg.anchor_prim_path if self._policy is not None else None

    @property
    def external_epoch(self) -> tuple[int, bool]:
        """Return reset identity and whether the current epoch needs its first publication."""
        with self._lock:
            self._raise_if_failed()
            return self._epoch, self._world_matrix is None

    @property
    def external_anchor_paths(self) -> tuple[str, ...]:
        """Native Xforms written together by the OVXR presentation host."""
        return (self._anchor_headset_path,)

    def commit_external_pose(self, reference, rendering_dt: float, epoch: int, commit) -> bool:
        """Advance the shared policy once and expose its input pose only after native seal.

        The host serializes this operation with scene publication. Old committed
        references cannot reseed a new reset epoch. A failed write invalidates the
        cached input pose and propagates; it never falls back to configured static data.
        """
        with self._lock:
            self._raise_if_failed()
            if epoch != self._epoch:
                return False
            try:
                matrix = np.asarray(self._policy.update(reference, rendering_dt)).T.copy()
                commit(matrix[np.newaxis])
            except BaseException as exc:
                self._world_matrix = None
                self._error = exc
                raise
            self._world_matrix = matrix
            return True

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("Dynamic XR anchor publication failed; recreate the session") from self._error
