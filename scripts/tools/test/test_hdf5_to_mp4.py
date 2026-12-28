# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test cases for HDF5 to MP4 conversion script."""

import os
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import pytest

from scripts.tools.hdf5_to_mp4 import get_num_demos, main, write_demo_to_mp4


@pytest.fixture(scope="class")
def temp_hdf5_file():
    """Create temporary HDF5 file with test data."""
    temp_file = tempfile.NamedTemporaryFile(suffix=".h5", delete=False)  # noqa: SIM115
    with h5py.File(temp_file.name, "w") as h5f:
        # Create test data structure
        for demo_id in range(2):  # Create 2 demos
            demo_group = h5f.create_group(f"data/demo_{demo_id}/obs")

            # Create RGB frames (2 frames per demo)
            rgb_data = np.random.randint(0, 255, (2, 704, 1280, 3), dtype=np.uint8)
            demo_group.create_dataset("table_cam", data=rgb_data)

            # Create RGB frames stored as floats in [0, 1]
            checkerboard = (np.indices((16, 16)).sum(axis=0) % 2).astype(np.float32)
            rgb_float_data = np.stack([checkerboard, 1.0 - checkerboard], axis=0)
            rgb_float_data = np.repeat(rgb_float_data[..., None], 3, axis=-1)
            demo_group.create_dataset("table_cam_float", data=rgb_float_data)

            # Create segmentation frames
            seg_data = np.random.randint(0, 255, (2, 704, 1280, 4), dtype=np.uint8)
            demo_group.create_dataset("table_cam_segmentation", data=seg_data)

            # Create normal maps
            normals_data = np.random.rand(2, 704, 1280, 3).astype(np.float32)
            demo_group.create_dataset("table_cam_normals", data=normals_data)

            # Create depth maps
            depth_data = np.random.rand(2, 704, 1280, 1).astype(np.float32)
            demo_group.create_dataset("table_cam_depth", data=depth_data)

    yield temp_file.name
    # Cleanup
    os.remove(temp_file.name)


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory."""
    temp_dir = tempfile.mkdtemp()  # noqa: SIM115
    yield temp_dir
    # Cleanup
    for file in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, file))
    os.rmdir(temp_dir)


class TestHDF5ToMP4:
    """Test cases for HDF5 to MP4 conversion functionality."""

    def test_get_num_demos(self, temp_hdf5_file):
        """Test the get_num_demos function."""
        num_demos = get_num_demos(temp_hdf5_file)
        assert num_demos == 2

    def test_write_demo_to_mp4_rgb(self, temp_hdf5_file, temp_output_dir):
        """Test writing RGB frames to MP4."""
        write_demo_to_mp4(temp_hdf5_file, 0, "data/demo_0/obs", "table_cam", temp_output_dir, 704, 1280)

        output_file = os.path.join(temp_output_dir, "demo_0_table_cam.mp4")
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

    def test_write_demo_to_mp4_float_rgb(self, temp_hdf5_file, temp_output_dir):
        """Test writing float RGB frames to MP4."""
        write_demo_to_mp4(temp_hdf5_file, 0, "data/demo_0/obs", "table_cam_float", temp_output_dir, 12, 20)

        output_file = os.path.join(temp_output_dir, "demo_0_table_cam_float.mp4")
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

        video = cv2.VideoCapture(output_file)
        decoded_frames = []
        while True:
            success, frame = video.read()
            if not success:
                break
            decoded_frames.append(frame)
        video.release()

        assert len(decoded_frames) == 2
        decoded_frames = np.stack(decoded_frames)
        assert decoded_frames.shape[1:3] == (12, 20)
        assert 60.0 < decoded_frames.mean() < 195.0

    def test_write_demo_to_mp4_segmentation(self, temp_hdf5_file, temp_output_dir):
        """Test writing segmentation frames to MP4."""
        write_demo_to_mp4(temp_hdf5_file, 0, "data/demo_0/obs", "table_cam_segmentation", temp_output_dir, 704, 1280)

        output_file = os.path.join(temp_output_dir, "demo_0_table_cam_segmentation.mp4")
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

    def test_write_demo_to_mp4_normals(self, temp_hdf5_file, temp_output_dir):
        """Test writing normal maps to MP4."""
        write_demo_to_mp4(temp_hdf5_file, 0, "data/demo_0/obs", "table_cam_normals", temp_output_dir, 704, 1280)

        output_file = os.path.join(temp_output_dir, "demo_0_table_cam_normals.mp4")
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

    def test_write_demo_to_mp4_shaded_segmentation(self, temp_hdf5_file, temp_output_dir):
        """Test writing shaded_segmentation frames to MP4."""
        write_demo_to_mp4(
            temp_hdf5_file,
            0,
            "data/demo_0/obs",
            "table_cam_shaded_segmentation",
            temp_output_dir,
            704,
            1280,
        )

        output_file = os.path.join(temp_output_dir, "demo_0_table_cam_shaded_segmentation.mp4")
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

    def test_write_demo_to_mp4_depth(self, temp_hdf5_file, temp_output_dir):
        """Test writing depth maps to MP4."""
        write_demo_to_mp4(temp_hdf5_file, 0, "data/demo_0/obs", "table_cam_depth", temp_output_dir, 704, 1280)

        output_file = os.path.join(temp_output_dir, "demo_0_table_cam_depth.mp4")
        assert os.path.exists(output_file)
        assert os.path.getsize(output_file) > 0

    def test_write_demo_to_mp4_depth_beyond_range(self, tmp_path: Path) -> None:
        """Depths beyond the video range are written as the farthest value."""
        hdf5_file = tmp_path / "depth.h5"
        depths = np.array([1.0, 1.8], dtype=np.float32)
        with h5py.File(hdf5_file, "w") as h5f:
            h5f["data/demo_0/obs/table_cam_depth"] = np.broadcast_to(depths[:, None, None, None], (2, 64, 64, 1))

        write_demo_to_mp4(hdf5_file, 0, "data/demo_0/obs", "table_cam_depth", tmp_path, 64, 64)

        video = cv2.VideoCapture(str(tmp_path / "demo_0_table_cam_depth.mp4"))
        near, far = (video.read()[1].mean() for _ in depths)
        video.release()
        assert near == pytest.approx(85.0, abs=5.0)
        assert far == pytest.approx(0.0, abs=5.0)

    def test_write_demo_to_mp4_invalid_demo(self, temp_hdf5_file, temp_output_dir):
        """Test writing with invalid demo ID."""
        with pytest.raises(KeyError):
            write_demo_to_mp4(
                temp_hdf5_file,
                999,  # Invalid demo ID
                "data/demo_999/obs",
                "table_cam",
                temp_output_dir,
                704,
                1280,
            )

    def test_write_demo_to_mp4_invalid_key(self, temp_hdf5_file, temp_output_dir):
        """Test writing with invalid input key."""
        with pytest.raises(KeyError):
            write_demo_to_mp4(temp_hdf5_file, 0, "data/demo_0/obs", "invalid_key", temp_output_dir, 704, 1280)

    def test_main_function(self, temp_hdf5_file, temp_output_dir):
        """Test the main function."""
        # Mock command line arguments
        import sys

        original_argv = sys.argv
        sys.argv = [
            "hdf5_to_mp4.py",
            "--input_file",
            temp_hdf5_file,
            "--output_dir",
            temp_output_dir,
            "--input_keys",
            "table_cam",
            "table_cam_segmentation",
            "--video_height",
            "704",
            "--video_width",
            "1280",
            "--framerate",
            "30",
        ]

        try:
            main()

            # Check if output files were created
            expected_files = [
                "demo_0_table_cam.mp4",
                "demo_0_table_cam_segmentation.mp4",
                "demo_1_table_cam.mp4",
                "demo_1_table_cam_segmentation.mp4",
            ]

            for file in expected_files:
                output_file = os.path.join(temp_output_dir, file)
                assert os.path.exists(output_file)
                assert os.path.getsize(output_file) > 0
        finally:
            # Restore original argv
            sys.argv = original_argv
