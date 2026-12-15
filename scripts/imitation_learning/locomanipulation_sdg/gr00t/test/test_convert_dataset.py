# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check that the GR00T converter produces the video stream advertised to LeRobot."""

from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest


def test_video_matches_lerobot_metadata(tmp_path: Path) -> None:
    """Round-trip RGB frames whose dimensions are odd before padding."""
    # The base image omits FFmpeg. The converter imports it at module scope.
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg", reason="requires the GR00T video encoder")
    from scripts.imitation_learning.locomanipulation_sdg.gr00t.convert_dataset import (
        create_info_json,
        extract_video_from_images,
    )

    images = np.zeros((3, 17, 25, 3), dtype=np.uint8)
    images[0, :, :, 0] = 255
    output = tmp_path / "episode.mp4"
    info = create_info_json(1, len(images), 1, 1, fps=10, image_shape=images.shape[1:])
    video = info["features"]["observation.images.ego_view"]

    extract_video_from_images(images, str(output), fps=info["fps"])

    with closing(imageio_ffmpeg.read_frames(str(output))) as frames:
        stream = next(frames)
        assert stream["codec"] == video["video_info"]["video.codec"]
        assert stream["size"] == (26, 18) == tuple(reversed(video["shape"][:2]))
        assert stream["fps"] == info["fps"]
        decoded = list(frames)
    assert len(decoded) == info["total_frames"]
    assert decoded[0][0] > 240 and decoded[0][2] < 15


@pytest.mark.parametrize("failure", ["encoder", "frame_count"])
def test_failed_encode_preserves_existing_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """An incomplete stream must fail validation before it replaces an existing recording."""
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg", reason="requires the GR00T video encoder")
    from scripts.imitation_learning.locomanipulation_sdg.gr00t.convert_dataset import extract_video_from_images

    output = tmp_path / "episode.mp4"
    output.write_bytes(b"previous recording")
    if failure == "encoder":
        monkeypatch.setattr(imageio_ffmpeg, "write_frames", Mock(side_effect=RuntimeError("Encoder failed")))
        message = "Encoder failed"
    else:
        monkeypatch.setattr(imageio_ffmpeg, "count_frames_and_secs", lambda path: (1, 0.05))
        message = "Incomplete video export"
    with pytest.raises(RuntimeError, match=message):
        extract_video_from_images(np.zeros((2, 16, 16, 3), dtype=np.uint8), str(output))
    assert output.read_bytes() == b"previous recording"
    assert list(tmp_path.iterdir()) == [output]
