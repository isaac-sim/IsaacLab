# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Recording card: screenshots, video capture options, and file naming."""

from types import SimpleNamespace

import numpy as np
import pytest
from isaaclab_visualizers.newton import newton_recording_card
from isaaclab_visualizers.newton.newton_recording_card import NewtonRecordingCard


class _Viewer:
    """Returns a small frame and records whether the HUD was requested."""

    def __init__(self):
        self.hud_requests = []

    def get_frame(self, *, render_ui=False):
        self.hud_requests.append(render_ui)
        return SimpleNamespace(numpy=lambda: np.zeros((4, 6, 3), dtype=np.uint8))


@pytest.fixture
def card(tmp_path):
    viewer = _Viewer()
    owner = SimpleNamespace(_viewer=viewer, cfg=SimpleNamespace(window=SimpleNamespace(fps=30)))
    card = NewtonRecordingCard(owner)
    card.output_dir = str(tmp_path)
    return card


def test_screenshot_saves_a_numbered_png_and_honors_include_hud(card):
    """Capture writes the next displayed frame once; the HUD checkbox picks the view alone or the window."""
    card.request_screenshot()
    card.capture()
    card.screenshot_hud = True
    card.request_screenshot()
    card.capture()
    card.capture()  # nothing pending: no further frame is read
    assert card._owner._viewer.hud_requests == [False, True]
    assert card.message.startswith("Saved screenshot")
    names = sorted(
        path.name for path in (newton_recording_card.resolve_output_dir(card.output_dir) / "screenshot").iterdir()
    )
    assert names == ["newton_0001.png", "newton_0002.png"]


def test_video_needs_ffmpeg(card, monkeypatch):
    """Without ffmpeg the card says so and does not start."""
    monkeypatch.setattr(newton_recording_card, "_ffmpeg_executable", lambda: None)
    card.start_video()
    assert not card.recording_video and "ffmpeg" in card.message


def test_video_frames_follow_the_include_hud_option(card, monkeypatch):
    """Each video frame is read with the card's HUD choice, and Stop then Save keeps the clip."""
    written = []

    class _Pipe:
        def write(self, data):
            written.append(len(data))

        def close(self):
            pass

    class _Encoder:
        stdin = _Pipe()

        def wait(self):
            card._video_temp.write_bytes(b"clip")

    monkeypatch.setattr(newton_recording_card, "_ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(newton_recording_card.subprocess, "Popen", lambda *args, **kwargs: _Encoder())
    card.video_hud = True
    card.start_video()
    card.capture()
    card.capture()
    card.stop_video()
    assert card._owner._viewer.hud_requests == [True, True] and written == [4 * 6 * 3] * 2
    assert card.unsaved_video
    card.save_video()
    assert card.video_path.endswith("newton_0001.mp4") and not card.unsaved_video


def test_a_capture_failure_is_shown_not_raised(card):
    """A viewer that cannot return a frame ends the recording and reports the error in the card."""

    def fail(*, render_ui=False):
        raise RuntimeError("paused")

    card._owner._viewer.get_frame = fail
    card.request_screenshot()
    card.capture()
    assert "paused" in card.message and not card._screenshot_pending


def test_a_dead_encoder_ends_the_video_and_drops_the_partial_clip(card, monkeypatch):
    """A broken pipe reaps ffmpeg, removes the partial file and leaves no unsaved video behind."""

    class _Stdin:
        closed = False

        def write(self, _data):
            raise BrokenPipeError

        def close(self):
            self.closed = True

    class _Process:
        def __init__(self, *args, **kwargs):
            self.stdin, self.waited = _Stdin(), False

        def wait(self, *args, **kwargs):
            self.waited = True

    created = []
    monkeypatch.setattr(newton_recording_card, "_ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(
        newton_recording_card.subprocess, "Popen", lambda *a, **k: created.append(_Process()) or created[-1]
    )
    card.start_video()
    card._video_temp.write_bytes(b"partial")
    card.capture()

    assert not card.recording_video and not card.unsaved_video and "ffmpeg stopped" in card.message
    assert created[0].stdin.closed and created[0].waited and not card._video_temp.exists()


def test_closing_with_an_unwritable_output_folder_does_not_raise(card, monkeypatch):
    """Saving a finished video on close must not stop the rest of the visualizer cleanup."""
    card._video_unsaved = card.output_dir  # any pending clip
    monkeypatch.setattr(card, "save_video", lambda: (_ for _ in ()).throw(OSError("read-only")))
    card.close()
