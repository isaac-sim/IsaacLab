# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from isaaclab.utils.datasets.motion_loader import MotionLibrary, resample_motion

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_resample_motion_normalizes_non_unit_quaternions_and_shortest_arc() -> None:
    """Resampling normalizes non-unit quaternions and takes the shortest arc across sign flips."""
    # Non-unit quaternions with unequal norms previously corrupted SLERP angles during resampling.
    q0 = [0.0, 0.0, 0.0, 3.0]
    q1 = [0.0, 0.0, 0.5 * math.sin(math.pi / 4.0), 0.5 * math.cos(math.pi / 4.0)]
    motion = {
        "root_pos_w": torch.tensor([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0]], dtype=torch.float32),
        "root_quat_w": torch.tensor([q0, q1], dtype=torch.float32),
        "joint_pos": torch.tensor([[0.0, 1.0], [1.0, 3.0]], dtype=torch.float32),
    }

    resampled = resample_motion(motion, source_fps=10.0, target_fps=20.0)
    assert len(resampled["root_quat_w"]) == 3
    expected_mid = torch.tensor(_yaw_quat_xyzw(math.pi / 4.0), dtype=torch.float32)
    torch.testing.assert_close(resampled["root_quat_w"][1], expected_mid, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(resampled["root_pos_w"][1], torch.tensor([1.0, 0.0, 1.0]))
    torch.testing.assert_close(resampled["joint_pos"][1], torch.tensor([0.5, 2.0]))

    # Sign-flipped second quaternion (representing the same 90 deg rotation) follows the same shortest arc.
    flipped = {**motion, "root_quat_w": torch.tensor([q0, [-x for x in q1]], dtype=torch.float32)}
    resampled_flipped = resample_motion(flipped, source_fps=10.0, target_fps=20.0)
    torch.testing.assert_close(resampled_flipped["root_quat_w"][1], expected_mid, atol=1e-6, rtol=1e-6)

    # Equal-rate fast path normalizes quaternions and preserves other tensors verbatim.
    same_rate = resample_motion(motion, source_fps=30.0, target_fps=30.0)
    torch.testing.assert_close(same_rate["root_quat_w"].norm(dim=-1), torch.ones(2), atol=1e-6, rtol=1e-6)
    assert same_rate["root_pos_w"] is motion["root_pos_w"]


def test_motion_library_npz_reordering_and_1d_fps_array(tmp_path: Path) -> None:
    """NPZ loading reorders named joints, converts WXYZ to XYZW, and accepts 1-element FPS arrays."""
    npz_path = _save_root_joint_npz(
        tmp_path / "named.npz",
        num_frames=4,
        joint_names=["j1", "j0"],
        fps=np.array([60.0], dtype=np.float32),  # 1-element array previously raised TypeError under NumPy 2
    )
    lib = MotionLibrary(str(npz_path), ["j0", "j1"], target_fps=60.0)
    assert lib.time_step_total == 4
    # Source stored j1=col0 (starts at 0), j0=col1 (starts at 1); reordered target puts j0 first.
    torch.testing.assert_close(lib.joint_pos[0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(lib.root_quat_w[0], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(
        lib.root_quat_w[-1], torch.tensor(_yaw_quat_xyzw(0.2), dtype=torch.float32), atol=1e-5, rtol=1e-5
    )

    # Omitted fps defaults to 50 Hz; mismatched fps or non-unit quaternions are rejected.
    default_fps_path = _save_root_joint_npz(tmp_path / "default50.npz", fps=None)
    assert MotionLibrary(str(default_fps_path), ["j0", "j1"], target_fps=50.0).time_step_total == 5
    with pytest.raises(ValueError, match="must be sampled at"):
        MotionLibrary(str(default_fps_path), ["j0", "j1"], target_fps=30.0)

    bad_quat_path = _save_root_joint_npz(tmp_path / "bad_q.npz", quat_scale=2.0)
    with pytest.raises(ValueError, match="Non-unit root quaternions"):
        MotionLibrary(str(bad_quat_path), ["j0", "j1"], target_fps=50.0)


def test_motion_library_npz_scalar_fps_relative_tolerance(tmp_path: Path) -> None:
    """Accept scalar NPZ FPS within relative tolerance of target_fps and reject larger mismatches."""
    scalar_fps_path = _save_root_joint_npz(
        tmp_path / "scalar60.npz", num_frames=4, fps=np.array(60.0, dtype=np.float32)
    )
    # Relative difference of 1e-6 is within the 1e-5 tolerance; 1e-3 must still raise.
    lib = MotionLibrary(str(scalar_fps_path), ["j0", "j1"], target_fps=60.0 * (1.0 + 1e-6))
    assert lib.time_step_total == 4
    with pytest.raises(ValueError, match="must be sampled at"):
        MotionLibrary(str(scalar_fps_path), ["j0", "j1"], target_fps=60.0 * (1.0 + 1e-3))


def _yaw_quat_xyzw(angle: float) -> list[float]:
    """Return a unit XYZW quaternion representing a Z-axis rotation by ``angle`` radians."""
    return [0.0, 0.0, math.sin(0.5 * angle), math.cos(0.5 * angle)]


def _save_root_joint_npz(
    path: Path,
    *,
    num_frames: int = 5,
    joint_names: list[str] | None = None,
    fps: float | np.ndarray | None = 50.0,
    quat_scale: float = 1.0,
    joint_offset: float = 0.0,
) -> Path:
    """Write a root/joint NPZ clip using WXYZ root quaternions."""
    num_joints = len(joint_names) if joint_names is not None else 2
    t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
    root_pos = np.stack([t, np.zeros_like(t), np.ones_like(t)], axis=-1)
    angles = 0.2 * t
    root_quat_wxyz = np.stack(
        [np.cos(0.5 * angles), np.zeros_like(t), np.zeros_like(t), np.sin(0.5 * angles)], axis=-1
    ) * np.float32(quat_scale)
    joint_pos = np.stack([joint_offset + j + t for j in range(num_joints)], axis=-1).astype(np.float32)
    joint_vel = np.ones((num_frames, num_joints), dtype=np.float32)
    payload: dict[str, object] = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "root_pos_w": root_pos,
        "root_quat_w": root_quat_wxyz,
        "root_lin_vel_w": np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (num_frames, 1)),
        "root_ang_vel_w": np.tile(np.array([0.0, 0.0, 0.2], dtype=np.float32), (num_frames, 1)),
    }
    if joint_names is not None:
        payload["joint_names"] = np.array(joint_names)
    if fps is not None:
        payload["fps"] = np.asarray(fps, dtype=np.float32)
    np.savez(path, **payload)
    return path
