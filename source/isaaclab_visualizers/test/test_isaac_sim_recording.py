# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Isaac Sim viewer's Recording section: which camera it records and where files land."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from isaaclab_visualizers.isaac_sim.isaac_sim_recording import IsaacSimRecording
from PIL import Image


def _recording(tmp_path):
    cfg = SimpleNamespace(
        output_dir=str(tmp_path), filename_prefix="run", auto_increment=True, timestamp=False, video_fps=None
    )
    return IsaacSimRecording(cfg, {"Perspective Camera": "/viewport_0", "Tracking Camera": "sensor_0"}, fps=30)


def test_a_screenshot_is_the_next_frame_of_the_camera_in_front(tmp_path):
    recording = _recording(tmp_path)
    recording.follow("sensor_0")  # the Tracking Camera's tab came to the front
    recording.apply("screenshot", True)
    frame = np.full((4, 6, 4), 200, dtype=np.uint8)
    recording.capture("/viewport_0", frame, fresh=True)  # another camera's frame is not taken
    assert not recording.screenshot_path
    recording.capture("sensor_0", frame, fresh=False)  # an unchanged frame still answers a screenshot
    saved = tmp_path / "screenshot" / "run_0001.png"
    assert recording.screenshot_path == str(saved)
    assert np.asarray(Image.open(saved)).shape == (4, 6, 3)

    recording.follow(None)  # back to the Perspective Camera
    assert recording.source == "Perspective Camera"
    assert not [c for c in recording.controls() if c.get("id") == "recording.source"]  # no camera picker
