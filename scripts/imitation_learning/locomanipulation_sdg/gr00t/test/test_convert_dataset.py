# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Check that the GR00T converter produces the video stream advertised to LeRobot."""

from contextlib import closing

import numpy as np
import pytest


def test_video_matches_lerobot_metadata(tmp_path):
    """Round-trip RGB frames whose dimensions are even but not multiples of 16."""
    # The base image omits FFmpeg. The converter imports it at module scope.
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg", reason="requires the GR00T video encoder")
    from scripts.imitation_learning.locomanipulation_sdg.gr00t.convert_dataset import (
        create_info_json,
        extract_video_from_images,
    )

    images = np.zeros((3, 18, 26, 3), dtype=np.uint8)
    images[0, :, :, 0] = 255
    output = tmp_path / "episode.mp4"
    info = create_info_json(1, len(images), 1, 1, fps=10, image_shape=images.shape[1:])
    video = info["features"]["observation.images.ego_view"]

    extract_video_from_images(images, str(output), fps=info["fps"])

    with closing(imageio_ffmpeg.read_frames(str(output))) as frames:
        stream = next(frames)
        assert stream["codec"] == video["video_info"]["video.codec"]
        assert stream["size"] == tuple(reversed(video["shape"][:2]))
        assert stream["fps"] == info["fps"]
        decoded = list(frames)
    assert len(decoded) == info["total_frames"]
    assert decoded[0][0] > 240 and decoded[0][2] < 15
