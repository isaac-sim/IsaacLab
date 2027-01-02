# Copyright (c) 2024-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test cases for HDF5 to MP4 conversion script."""

import sys

import cv2
import h5py
import numpy as np
import pytest

from scripts.tools.hdf5_to_mp4 import main


@pytest.fixture
def export_args(tmp_path):
    """RecorderManager can leave gaps when it exports only successful demonstrations."""
    path = tmp_path / "recording.h5"
    with h5py.File(path, "w") as f:
        for demo_id in (2, 10):
            obs = f.create_group(f"data/demo_{demo_id}/obs")
            obs["table_cam"] = np.full((2, 16, 16, 3), demo_id * 20, dtype=np.uint8)
            checkerboard = (np.indices((16, 16)).sum(axis=0) % 2).astype(np.float32)
            obs["table_cam_float"] = np.repeat(np.stack([checkerboard, 1 - checkerboard])[..., None], 3, axis=-1)
            obs["table_cam_segmentation"] = np.full((2, 16, 16, 4), 200, dtype=np.uint8)
            obs["table_cam_normals"] = np.zeros((2, 16, 16, 3), dtype=np.float32)
            depths = np.array([1.0, 1.8], dtype=np.float32)
            obs["table_cam_depth"] = np.broadcast_to(depths[:, None, None, None], (2, 16, 16, 1))

    paths = ["--input_file", str(path), "--output_dir", str(tmp_path)]
    return ["hdf5_to_mp4.py", *paths, "--video_height", "12", "--video_width", "20"]


def test_export_recorded_demos(export_args, tmp_path, monkeypatch):
    keys = ["table_cam", "table_cam_segmentation", "table_cam_normals", "table_cam_shaded_segmentation"]
    monkeypatch.setattr(sys, "argv", [*export_args, "--input_keys", *keys])
    main()

    videos = {p.name for p in tmp_path.glob("*.mp4") if p.stat().st_size}
    assert videos == {f"demo_{i}_{key}.mp4" for i in (2, 10) for key in keys}
    expected_means = {"demo_2_table_cam": 40, "demo_10_table_cam": 200, "demo_2_table_cam_shaded_segmentation": 100}
    for name, expected in expected_means.items():
        video = cv2.VideoCapture(str(tmp_path / f"{name}.mp4"))
        assert video.read()[1].mean() == pytest.approx(expected, abs=5.0)
        video.release()


def test_unopenable_output_reports_path(export_args, tmp_path, monkeypatch):
    # A directory at the target path prevents even an MP4-capable backend from opening the file.
    (tmp_path / "demo_2_table_cam.mp4").mkdir()
    monkeypatch.setattr(sys, "argv", [*export_args, "--demo_id", "2", "--input_keys", "table_cam"])
    with pytest.raises(RuntimeError, match=r"demo_2_table_cam\.mp4"):
        main()


def test_export_selected_demo(export_args, tmp_path, monkeypatch):
    keys = ["table_cam_float", "table_cam_depth"]
    monkeypatch.setattr(sys, "argv", [*export_args, "--demo_id", "10", "--input_keys", *keys])
    main()

    assert {p.name for p in tmp_path.glob("*.mp4")} == {"demo_10_table_cam_float.mp4", "demo_10_table_cam_depth.mp4"}
    video = cv2.VideoCapture(str(tmp_path / "demo_10_table_cam_float.mp4"))
    frames = np.stack([video.read()[1], video.read()[1]])
    assert not video.read()[0]
    video.release()
    assert frames.shape == (2, 12, 20, 3)
    assert 60.0 < frames.mean() < 195.0

    # Depths beyond the display range stay black instead of wrapping to bright pixels.
    video = cv2.VideoCapture(str(tmp_path / "demo_10_table_cam_depth.mp4"))
    near, far = video.read()[1], video.read()[1]
    video.release()
    assert near.mean() == pytest.approx(85.0, abs=5.0)
    assert far.mean() == pytest.approx(0.0, abs=5.0)


@pytest.mark.parametrize("args", [["--demo_id", "1", "--input_keys", "table_cam"], ["--input_keys", "missing"]])
def test_missing_demo_or_observation(export_args, args, monkeypatch):
    monkeypatch.setattr(sys, "argv", [*export_args, *args])
    with pytest.raises(KeyError):
        main()


def test_ambiguous_demo_name(export_args, tmp_path, monkeypatch):
    with h5py.File(tmp_path / "recording.h5", "r+") as f:
        f["data/demo_02"] = f["data/demo_2"]
    monkeypatch.setattr(sys, "argv", [*export_args, "--input_keys", "table_cam"])
    with pytest.raises(ValueError, match="demo_02"):
        main()
    assert not list(tmp_path.glob("*.mp4"))
