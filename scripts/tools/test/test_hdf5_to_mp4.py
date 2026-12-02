# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the HDF5 to MP4 conversion script."""

import sys

import cv2
import h5py
import numpy as np
import pytest

from scripts.tools.hdf5_to_mp4 import main, write_demo_to_mp4

_HEIGHT, _WIDTH = 12, 20


@pytest.fixture(scope="module")
def hdf5_file(tmp_path_factory):
    """Two demos of two tiny frames for every supported camera modality."""
    path = tmp_path_factory.mktemp("hdf5") / "demos.h5"
    rng = np.random.default_rng(0)
    checkerboard = (np.indices((16, 16)).sum(axis=0) % 2).astype(np.float32)
    float_rgb = np.repeat(np.stack([checkerboard, 1.0 - checkerboard])[..., None], 3, axis=-1)
    with h5py.File(path, "w") as h5f:
        for demo_id in range(2):
            obs = h5f.create_group(f"data/demo_{demo_id}/obs")
            obs.create_dataset("table_cam", data=rng.integers(0, 255, (2, 16, 16, 3), dtype=np.uint8))
            obs.create_dataset("table_cam_float", data=float_rgb)
            obs.create_dataset("table_cam_segmentation", data=rng.integers(0, 255, (2, 16, 16, 4), dtype=np.uint8))
            obs.create_dataset("table_cam_normals", data=rng.random((2, 16, 16, 3), dtype=np.float32))
            obs.create_dataset("table_cam_depth", data=rng.random((2, 16, 16, 1), dtype=np.float32))
    return str(path)


def _decode(path) -> np.ndarray:
    video = cv2.VideoCapture(str(path))
    frames = []
    while True:
        success, frame = video.read()
        if not success:
            break
        frames.append(frame)
    video.release()
    return np.stack(frames)


@pytest.mark.parametrize(
    "input_key",
    [
        "table_cam_float",
        "table_cam_segmentation",
        "table_cam_normals",
        "table_cam_shaded_segmentation",
        "table_cam_depth",
    ],
)
def test_write_demo_to_mp4_encodes_every_frame_at_the_requested_size(hdf5_file, tmp_path, input_key):
    """Each modality, including the shaded-segmentation key remap, encodes every frame resized to the video size."""
    write_demo_to_mp4(hdf5_file, 0, "data/demo_0/obs", input_key, str(tmp_path), _HEIGHT, _WIDTH)

    frames = _decode(tmp_path / f"demo_0_{input_key}.mp4")
    assert frames.shape[:3] == (2, _HEIGHT, _WIDTH)
    if input_key == "table_cam_float":
        # float frames in [0, 1] must be scaled to uint8, not truncated to black
        assert 60.0 < frames.mean() < 195.0


def test_main_writes_one_video_per_demo_and_key(hdf5_file, tmp_path, monkeypatch):
    """main() converts every demo in the file for every requested key."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hdf5_to_mp4.py",
            "--input_file",
            hdf5_file,
            "--output_dir",
            str(tmp_path),
            "--input_keys",
            "table_cam",
            "table_cam_segmentation",
            "--video_height",
            str(_HEIGHT),
            "--video_width",
            str(_WIDTH),
        ],
    )

    main()

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "demo_0_table_cam.mp4",
        "demo_0_table_cam_segmentation.mp4",
        "demo_1_table_cam.mp4",
        "demo_1_table_cam_segmentation.mp4",
    ]
