# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from isaaclab.utils.datasets.motion_loader import (
    CsvMotionCfg,
    MotionLibrary,
    MotionLoader,
    load_csv_motion,
    resample_motion,
)

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_load_csv_motion_headerless_scales_positions_and_angles(tmp_path: Path) -> None:
    """Headerless CSV applies position/angle scaling and preserves direct quaternion inputs."""
    q0 = [0.0, 0.0, 0.0, 1.0]
    q1 = _yaw_quat_xyzw(math.pi / 2.0)
    csv_path = _write_csv(
        tmp_path / "clip.csv",
        [
            [100.0, 200.0, 50.0, *q0, 90.0, -45.0],
            [150.0, 250.0, 60.0, *q1, 180.0, 45.0],
        ],
    )
    cfg = CsvMotionCfg(position_scale=0.01, angles_in_degrees=True)
    motion = load_csv_motion(csv_path, ["j0", "j1"], cfg)

    assert set(motion.keys()) == {"root_pos_w", "root_quat_w", "joint_pos"}
    torch.testing.assert_close(
        motion["root_pos_w"], torch.tensor([[1.0, 2.0, 0.5], [1.5, 2.5, 0.6]], dtype=torch.float32)
    )
    torch.testing.assert_close(
        motion["joint_pos"],
        torch.tensor([[math.pi / 2.0, -math.pi / 4.0], [math.pi, math.pi / 4.0]], dtype=torch.float32),
    )
    torch.testing.assert_close(motion["root_quat_w"][0], torch.tensor(q0, dtype=torch.float32), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(motion["root_quat_w"][1], torch.tensor(q1, dtype=torch.float32), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("rotation_format", ["wxyz", "euler_xyz"])
def test_load_csv_motion_header_named_velocities_and_world_rotation(tmp_path: Path, rotation_format: str) -> None:
    """Named CSV parses WXYZ/Euler rotations, optional velocities, and left-multiplies world_rotation."""
    # Frame 1 rotates +90 deg around X; world_rotation rotates +90 deg around Z.
    # Because X and Z rotations do not commute, q_z * q_x = (0.5, 0.5, 0.5, 0.5) verifies composition order.
    half = math.sqrt(0.5)
    if rotation_format == "wxyz":
        rot_cols = ["qw", "qx", "qy", "qz"]
        rot_row0 = [1.0, 0.0, 0.0, 0.0]
        rot_row1 = [half, half, 0.0, 0.0]
    else:
        rot_cols = ["rx", "ry", "rz"]
        rot_row0 = [0.0, 0.0, 0.0]
        rot_row1 = [90.0, 0.0, 0.0]

    header = ["px", "py", "pz", *rot_cols, "q_a", "q_b", "vx", "vy", "vz", "wx", "wy", "wz", "dq_a", "dq_b"]
    rows = [
        [1.0, 0.0, 2.0, *rot_row0, 0.0, 10.0, 1.0, 0.0, 0.0, 90.0, 0.0, 0.0, 180.0, -90.0],
        [2.0, 0.0, 2.0, *rot_row1, 30.0, 20.0, 0.0, 1.0, 0.0, 0.0, 180.0, 0.0, 90.0, 0.0],
    ]
    csv_path = _write_csv(tmp_path / f"named_{rotation_format}.csv", rows, header=header)

    world_q = (0.0, 0.0, half, half)  # +90 deg yaw: maps (x, y, z) -> (-y, x, z)
    cfg = CsvMotionCfg(
        header=True,
        root_position=["px", "py", "pz"],
        root_rotation=rot_cols,
        rotation_format=rotation_format,
        joint_column_template="q_{name}",
        angles_in_degrees=True,
        world_rotation=world_q,
        root_linear_velocity=["vx", "vy", "vz"],
        root_angular_velocity=["wx", "wy", "wz"],
        joint_velocity_columns={"a": "dq_a", "b": "dq_b"},
    )
    motion = load_csv_motion(csv_path, ["a", "b"], cfg)

    expected_pos = torch.tensor([[0.0, 1.0, 2.0], [0.0, 2.0, 2.0]], dtype=torch.float32)
    expected_quat = torch.tensor([[0.0, 0.0, half, half], [0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
    expected_lin_vel = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float32)
    expected_ang_vel = torch.tensor([[0.0, math.pi / 2.0, 0.0], [-math.pi, 0.0, 0.0]], dtype=torch.float32)

    torch.testing.assert_close(motion["root_pos_w"], expected_pos, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(motion["root_quat_w"], expected_quat, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(motion["root_lin_vel_w"], expected_lin_vel, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(motion["root_ang_vel_w"], expected_ang_vel, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        motion["joint_vel"],
        torch.tensor([[math.pi, -math.pi / 2.0], [math.pi / 2.0, 0.0]], dtype=torch.float32),
        atol=1e-5,
        rtol=1e-5,
    )


def test_load_csv_motion_validation_errors(tmp_path: Path) -> None:
    """Reject malformed CSV configs, duplicate headers, bad columns, and degenerate values."""
    valid_csv = _write_csv(
        tmp_path / "valid.csv",
        [[0, 0, 1, 0, 0, 0, 1, 0.1, 0.2], [1, 0, 1, 0, 0, 0, 1, 0.2, 0.3]],
    )
    short_csv = _write_csv(tmp_path / "short.csv", [[0, 0, 1, 0, 0, 0, 1, 0.1]])
    zero_quat_csv = _write_csv(tmp_path / "zero_q.csv", [[0, 0, 1, 0, 0, 0, 0, 0.1], [1, 0, 1, 0, 0, 0, 1, 0.2]])
    dup_header_csv = _write_csv(
        tmp_path / "dup_h.csv",
        [[0, 0, 1, 0, 0, 0, 1, 0.1], [1, 0, 1, 0, 0, 0, 1, 0.2]],
        header=["a", "a", "z", "qx", "qy", "qz", "qw", "j0"],
    )

    with pytest.raises(ValueError, match="position_scale"):
        load_csv_motion(valid_csv, ["j0"], CsvMotionCfg(position_scale=0.0))
    with pytest.raises(ValueError, match="rotation format"):
        load_csv_motion(valid_csv, ["j0"], CsvMotionCfg(rotation_format="axis_angle"))
    with pytest.raises(ValueError, match="unique"):
        load_csv_motion(valid_csv, ["j0", "j0"], CsvMotionCfg())
    with pytest.raises(ValueError, match="at least two frames"):
        load_csv_motion(short_csv, ["j0"], CsvMotionCfg())
    with pytest.raises(ValueError, match="Invalid root quaternion"):
        load_csv_motion(zero_quat_csv, ["j0"], CsvMotionCfg())
    with pytest.raises(ValueError, match="Duplicate CSV column"):
        load_csv_motion(dup_header_csv, ["j0"], CsvMotionCfg(header=True))
    with pytest.raises(ValueError, match="joint velocity columns"):
        load_csv_motion(valid_csv, ["j0", "j1"], CsvMotionCfg(joint_velocity_columns={"j0": 7}))
    with pytest.raises(ValueError, match="world_rotation"):
        load_csv_motion(valid_csv, ["j0"], CsvMotionCfg(world_rotation=(0.0, 0.0, 0.0, 2.0)))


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


def test_resample_motion_validation_errors() -> None:
    """Reject non-positive rates, mismatched frame lengths, and clips shorter than one transition."""
    valid = {
        "root_pos_w": torch.zeros((3, 3)),
        "root_quat_w": torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3),
    }
    with pytest.raises(ValueError, match="frame rates"):
        resample_motion(valid, source_fps=-10.0, target_fps=50.0)
    with pytest.raises(ValueError, match="at least two frames"):
        resample_motion({"root_pos_w": torch.zeros((2, 3)), "root_quat_w": valid["root_quat_w"]}, 30.0, 50.0)
    with pytest.raises(ValueError, match="shorter than one control transition"):
        resample_motion(
            {"root_pos_w": torch.zeros((2, 3)), "root_quat_w": torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2)},
            source_fps=100.0,
            target_fps=10.0,
        )


def test_motion_library_multi_clip_velocity_isolation_and_sharding(tmp_path: Path) -> None:
    """Concatenate NPY clips without cross-boundary velocity bleed and verify deterministic sharding."""
    dt = 0.02  # 50 Hz
    omega = 2.0  # rad/s about Z

    def _make_npy_clip(path: Path, x0: float, vx: float, yaw0: float, num_frames: int) -> None:
        rows = []
        for k in range(num_frames):
            t = k * dt
            rows.append([x0 + vx * t, 0.0, 1.0, *_yaw_quat_xyzw(yaw0 + omega * t), 0.1 + t, -0.2 - 2.0 * t])
        np.save(path, np.asarray(rows, dtype=np.float32))

    # Discontinuous jump in position and orientation between clip_a and clip_b must not leak into velocities.
    _make_npy_clip(tmp_path / "a_walk.npy", x0=0.0, vx=1.0, yaw0=0.0, num_frames=5)
    _make_npy_clip(tmp_path / "b_turn.npy", x0=100.0, vx=-3.0, yaw0=2.0, num_frames=2)

    lib = MotionLibrary(str(tmp_path), ["j0", "j1"], source_fps=50.0, target_fps=50.0)
    assert lib.names == ["a_walk", "b_turn"]
    assert lib.time_step_total == 7
    torch.testing.assert_close(lib.motion_starts, torch.tensor([0, 5]))
    torch.testing.assert_close(lib.motion_ends, torch.tensor([5, 7]))

    # Velocities in clip 0 and 2-frame clip 1 match their analytical derivatives with zero boundary bleed.
    torch.testing.assert_close(lib.root_lin_vel_w[:5, 0], torch.full((5,), 1.0), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lib.root_lin_vel_w[5:, 0], torch.full((2,), -3.0), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lib.root_ang_vel_w[:, 2], torch.full((7,), omega), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lib.joint_vel[:, 0], torch.ones(7), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lib.joint_vel[:, 1], torch.full((7,), -2.0), atol=1e-4, rtol=1e-4)

    # Sharding partitions clips deterministically across ranks.
    shard0 = MotionLibrary(str(tmp_path), ["j0", "j1"], source_fps=50.0, target_fps=50.0, shard_index=0, shard_count=2)
    shard1 = MotionLibrary(str(tmp_path), ["j0", "j1"], source_fps=50.0, target_fps=50.0, shard_index=1, shard_count=2)
    assert shard0.names == ["a_walk"]
    assert shard1.names == ["b_turn"]
    with pytest.raises(ValueError, match="shard index"):
        MotionLibrary(str(tmp_path), ["j0", "j1"], shard_index=2, shard_count=2)
    with pytest.raises(ValueError, match="at least one clip per rank"):
        MotionLibrary(str(tmp_path), ["j0", "j1"], shard_index=2, shard_count=3)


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


def test_motion_loader_full_body_npz_and_legacy_json_metadata(tmp_path: Path) -> None:
    """Full-body NPZ reorders bodies/joints, converts WXYZ to XYZW, and verifies legacy SHA-256 sidecars."""
    npz_path = _save_full_body_npz(
        tmp_path / "full.npz",
        body_names=["left_foot", "pelvis", "right_foot"],
        joint_names=["knee", "hip"],
        embed_names=True,
    )
    loader = MotionLoader(str(npz_path), body_names=["pelvis", "right_foot"], joint_names=["hip", "knee"], device="cpu")
    assert loader.fps == pytest.approx(50.0)
    assert loader.time_step_total == 4
    assert loader.body_pos_w.shape == (4, 2, 3)
    assert loader.joint_pos.shape == (4, 2)
    # Root aliases match body index 0 (pelvis), whose WXYZ [cos(0.1), 0, 0, sin(0.1)] became XYZW.
    torch.testing.assert_close(loader.root_pos_w, loader.body_pos_w[:, 0])
    torch.testing.assert_close(
        loader.root_quat_w[0], torch.tensor(_yaw_quat_xyzw(0.2), dtype=torch.float32), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(loader.clip_end(torch.tensor([0, 3])), torch.tensor([4, 4]))

    # Legacy sidecar JSON metadata with SHA-256 verification.
    legacy_npz = _save_full_body_npz(
        tmp_path / "legacy.npz",
        body_names=["pelvis", "hand"],
        joint_names=["j0"],
        embed_names=False,
    )
    sidecar = tmp_path / "legacy.json"
    digest = hashlib.sha256(legacy_npz.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps({"body_names": ["pelvis", "hand"], "joint_names": ["j0"], "sha256": digest}))
    legacy_loader = MotionLoader(str(legacy_npz), body_names=["pelvis"], joint_names=["j0"], device="cpu")
    assert legacy_loader.time_step_total == 4

    sidecar.write_text(json.dumps({"body_names": ["pelvis", "hand"], "joint_names": ["j0"], "sha256": "0" * 64}))
    with pytest.raises(ValueError, match="metadata does not match"):
        MotionLoader(str(legacy_npz), body_names=["pelvis"], joint_names=["j0"], device="cpu")


def test_motion_loader_pose_only_fk_callback_chunking_and_clip_end(tmp_path: Path) -> None:
    """Pose-only inputs require a forward_kinematics callback, evaluate it in chunks, and track clip ends."""
    clip_a = _save_root_joint_npz(tmp_path / "01_a.npz", num_frames=4, fps=50.0)
    _save_root_joint_npz(tmp_path / "02_b.npz", num_frames=6, fps=50.0)

    with pytest.raises(ValueError, match="forward_kinematics"):
        MotionLoader(str(clip_a), body_names=["pelvis"], joint_names=["j0", "j1"], device="cpu")

    seen_chunks: list[int] = []

    def fake_fk(state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        root_pos, root_quat, root_lin_vel, root_ang_vel, _, _ = state
        seen_chunks.append(len(root_pos))
        child_pos = root_pos + torch.tensor([0.0, 0.0, 0.5], dtype=root_pos.dtype)
        body_pos = torch.stack([root_pos, child_pos], dim=1)
        body_quat = torch.stack([root_quat, root_quat], dim=1)
        body_lin_vel = torch.stack([root_lin_vel, root_lin_vel], dim=1)
        body_ang_vel = torch.stack([root_ang_vel, root_ang_vel], dim=1)
        return body_pos, body_quat, body_lin_vel, body_ang_vel

    loader = MotionLoader(
        str(tmp_path),
        body_names=["pelvis", "torso"],
        joint_names=["j0", "j1"],
        device="cpu",
        forward_kinematics=fake_fk,
        target_fps=50.0,
    )
    assert seen_chunks == [10]
    assert loader.body_pos_w.shape == (10, 2, 3)
    torch.testing.assert_close(
        loader.body_pos_w[:, 1] - loader.body_pos_w[:, 0], torch.tensor([0.0, 0.0, 0.5]).expand(10, 3)
    )
    # clip_end respects concatenated clip boundaries [0, 4) and [4, 10).
    torch.testing.assert_close(loader.clip_end(torch.tensor([0, 3, 4, 9])), torch.tensor([4, 4, 10, 10]))


def _write_csv(path: Path, rows: list[list[float]], header: list[str] | None = None, delimiter: str = ",") -> Path:
    """Write a numeric CSV file for motion-loader tests."""
    lines = []
    if header is not None:
        lines.append(delimiter.join(header))
    for row in rows:
        lines.append(delimiter.join(f"{val:.8g}" for val in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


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


def _save_full_body_npz(
    path: Path,
    *,
    body_names: list[str],
    joint_names: list[str],
    num_frames: int = 4,
    fps: float = 50.0,
    embed_names: bool = True,
) -> Path:
    """Write a full-body NPZ clip using WXYZ body quaternions."""
    num_bodies = len(body_names)
    num_joints = len(joint_names)
    body_pos = np.arange(num_frames * num_bodies * 3, dtype=np.float32).reshape(num_frames, num_bodies, 3) * 0.01
    body_quat = np.zeros((num_frames, num_bodies, 4), dtype=np.float32)
    for b in range(num_bodies):
        ang = 0.1 * (b + 1)
        body_quat[:, b, 0] = math.cos(0.5 * ang)
        body_quat[:, b, 3] = math.sin(0.5 * ang)
    payload: dict[str, object] = {
        "fps": np.array(fps, dtype=np.float32),
        "joint_pos": np.arange(num_frames * num_joints, dtype=np.float32).reshape(num_frames, num_joints) * 0.1,
        "joint_vel": np.ones((num_frames, num_joints), dtype=np.float32),
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": np.full((num_frames, num_bodies, 3), 0.5, dtype=np.float32),
        "body_ang_vel_w": np.full((num_frames, num_bodies, 3), 0.25, dtype=np.float32),
    }
    if embed_names:
        payload["body_names"] = np.array(body_names)
        payload["joint_names"] = np.array(joint_names)
    np.savez(path, **payload)
    return path
