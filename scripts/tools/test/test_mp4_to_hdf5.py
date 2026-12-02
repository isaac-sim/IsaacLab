# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the MP4 to HDF5 conversion script."""

import sys

import cv2
import h5py
import numpy as np
import pytest

from scripts.tools.mp4_to_hdf5 import get_frames_from_mp4, main, process_video_and_demo

_OBS_KEYS = ("eef_pos", "eef_quat", "gripper_pos", "table_cam", "wrist_cam")


def _write_demos(path, num_demos, num_steps, size=(16, 24)):
    """Write an HDF5 file with ``num_demos`` demos of ``num_steps`` steps and ``size`` camera frames."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as h5f:
        for demo_id in range(num_demos):
            demo = h5f.create_group(f"data/demo_{demo_id}")
            obs = demo.create_group("obs")
            demo.create_dataset("actions", data=rng.random((num_steps, 7), dtype=np.float32))
            obs.create_dataset("eef_pos", data=rng.random((num_steps, 3), dtype=np.float32))
            obs.create_dataset("eef_quat", data=rng.random((num_steps, 4), dtype=np.float32))
            obs.create_dataset("gripper_pos", data=rng.random((num_steps, 1), dtype=np.float32))
            obs.create_dataset("table_cam", data=np.zeros((num_steps, *size, 3), dtype=np.uint8))
            obs.create_dataset("wrist_cam", data=np.zeros((num_steps, *size, 3), dtype=np.uint8))
            demo.attrs["num_samples"] = num_steps
    return str(path)


def _write_video(path, num_frames, size=(32, 32)):
    height, width = size
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    for _ in range(num_frames):
        video.write(np.full((height, width, 3), 100, dtype=np.uint8))
    video.release()
    return str(path)


def test_get_frames_from_mp4_resizes_every_frame(tmp_path):
    video_path = _write_video(tmp_path / "demo_0_table_cam.mp4", 10)

    frames = get_frames_from_mp4(video_path, 16, 24)

    assert frames.shape == (10, 16, 24, 3)
    assert frames.dtype == np.uint8


def test_process_video_and_demo_copies_demo_with_video_frames_at_camera_size(tmp_path):
    hdf5_path = _write_demos(tmp_path / "in.h5", num_demos=1, num_steps=10)
    video_path = _write_video(tmp_path / "demo_0_table_cam.mp4", 10)

    with h5py.File(hdf5_path, "r") as f_in, h5py.File(tmp_path / "out.h5", "w") as f_out:
        process_video_and_demo(f_in, f_out, video_path, 0, 2)

        demo = f_out["data/demo_2"]
        assert demo.attrs["num_samples"] == 10
        assert demo["actions"].shape == (10, 7)
        assert demo["obs/eef_pos"].shape == (10, 3)
        assert demo["obs/eef_quat"].shape == (10, 4)
        assert demo["obs/gripper_pos"].shape == (10, 1)
        assert demo["obs/table_cam"].shape == (10, 16, 24, 3)
        assert demo["obs/wrist_cam"].shape == (10, 16, 24, 3)


@pytest.mark.parametrize("num_video_frames", [6, 14])
def test_process_video_and_demo_frame_count_mismatch(tmp_path, num_video_frames):
    """A video shorter or longer than the demo yields a demo with one consistent length."""
    hdf5_path = _write_demos(tmp_path / "in.h5", num_demos=1, num_steps=10)
    video_path = _write_video(tmp_path / "demo_0_table_cam.mp4", num_video_frames)
    expected = min(10, num_video_frames)

    with h5py.File(hdf5_path, "r") as f_in, h5py.File(tmp_path / "out.h5", "w") as f_out:
        with pytest.warns(UserWarning, match="frames but the demo has"):
            process_video_and_demo(f_in, f_out, video_path, 0, 1)

        demo = f_out["data/demo_1"]
        assert demo.attrs["num_samples"] == expected
        assert demo["actions"].shape[0] == expected
        for key in _OBS_KEYS:
            assert demo["obs"][key].shape[0] == expected


def test_process_video_and_demo_empty_video(tmp_path):
    """A video without readable frames raises an error."""
    hdf5_path = _write_demos(tmp_path / "in.h5", num_demos=1, num_steps=10)
    video_path = _write_video(tmp_path / "demo_0_table_cam.mp4", 0)

    with h5py.File(hdf5_path, "r") as f_in, h5py.File(tmp_path / "out.h5", "w") as f_out:
        with pytest.raises(ValueError, match="No frames could be read"):
            process_video_and_demo(f_in, f_out, video_path, 0, 1)


def test_main_copies_original_demos_and_appends_one_per_video(tmp_path, monkeypatch):
    hdf5_path = _write_demos(tmp_path / "in.h5", num_demos=2, num_steps=10)
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    for demo_id in range(2):
        _write_video(videos_dir / f"demo_{demo_id}_table_cam.mp4", 10)
    output_path = tmp_path / "out.h5"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mp4_to_hdf5.py",
            "--input_file",
            hdf5_path,
            "--videos_dir",
            str(videos_dir),
            "--output_file",
            str(output_path),
        ],
    )

    main()

    with h5py.File(output_path, "r") as f:
        assert sorted(f["data"]) == ["demo_0", "demo_1", "demo_2", "demo_3"]
        for demo_id in (2, 3):
            for key in _OBS_KEYS:
                assert f"data/demo_{demo_id}/obs/{key}" in f
