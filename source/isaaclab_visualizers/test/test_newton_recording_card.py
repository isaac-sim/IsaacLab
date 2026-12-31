# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Recording card: screenshots, video capture options, and file naming."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from isaaclab_visualizers.newton import newton_recording_card
from isaaclab_visualizers.newton.newton_recording_card import NewtonRecordingCard


class _Viewer:
    """Returns a small frame and records whether the HUD was requested."""

    def __init__(self):
        self.hud_requests = []
        self.frame = np.zeros((4, 6, 3), dtype=np.uint8)
        self.renderer = SimpleNamespace(_workspace_rect=None)
        self._scene_rendered = True

    def get_frame(self, *, render_ui=False):
        self.hud_requests.append(render_ui)
        return SimpleNamespace(numpy=lambda: self.frame)


@pytest.fixture
def card(tmp_path):
    viewer = _Viewer()
    owner = SimpleNamespace(_viewer=viewer, cfg=SimpleNamespace(window=SimpleNamespace(fps=30)))
    card = NewtonRecordingCard(owner)
    card.output_dir = str(tmp_path)
    return card


@pytest.fixture
def clock(monkeypatch):
    """A clock the test advances by hand."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(newton_recording_card.time, "monotonic", lambda: clock.now)
    return clock


@pytest.fixture
def encoder(card, monkeypatch):
    """Replace ffmpeg by a process that keeps what it is sent and writes a clip file when it ends."""

    class _Encoder:
        def __init__(self):
            self.written, self.code, self.close_error = [], 0, None
            self.stdin = SimpleNamespace(write=self.written.append, close=self._close)

        def _close(self):
            if self.close_error is not None:
                raise self.close_error

        def wait(self):
            card._video_temp.write_bytes(b"clip")
            return self.code

    encoder = _Encoder()
    monkeypatch.setattr(newton_recording_card, "_ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(newton_recording_card.subprocess, "Popen", lambda *args, **kwargs: encoder)
    return encoder


def test_an_unknown_home_folder_is_a_plain_folder_name():
    """The Folder field resolves on every frame, so a half-typed ``~name`` must not raise."""
    assert newton_recording_card.resolve_output_dir("~no-such-user/clips").parts[-2:] == ("~no-such-user", "clips")


def test_open_folder_creates_the_folder_and_reports_a_missing_file_manager(card, tmp_path, monkeypatch):
    """The button works before anything was recorded, and a machine without a file manager gets a message."""
    opened = []
    monkeypatch.setattr(newton_recording_card, "_open_in_file_manager", opened.append)
    card.output_dir = str(tmp_path / "new")
    card.open_folder()
    assert opened == [tmp_path / "new"] and opened[0].is_dir() and not card.message

    monkeypatch.setattr(newton_recording_card, "_open_in_file_manager", Mock(side_effect=FileNotFoundError("xdg-open")))
    card.open_folder()
    assert card.message.startswith("Could not open") and "xdg-open" in card.message


def test_a_view_alone_that_newton_did_not_draw_is_cropped_to_the_viewport(card):
    """An RTX or sensor image fills only the docked viewport, so without the HUD the rest is cut off."""
    viewer = card._owner._viewer
    viewer.frame[1:3, 2:5] = 255  # rows from the top
    viewer.renderer._workspace_rect, viewer._scene_rendered = (2, 1, 3, 2), False  # y from the bottom
    assert card._read_frame(hud=False).shape == (2, 3, 3) and card._read_frame(hud=False).all()
    assert card._read_frame(hud=True).shape == (4, 6, 3)
    viewer._scene_rendered = True  # Newton redraws its own scene at window size
    assert card._read_frame(hud=False).shape == (4, 6, 3)


def test_video_keeps_real_time_at_any_window_rate(card, clock, encoder):
    """Slow windows repeat frames and fast ones skip them, so the clip lasts as long as the recording."""
    card.start_video()
    for clock.now in (0.0, 0.1, 0.101, 0.2):  # at 30 fps: frames 0, 3, 3 (nothing due) and 6
        card.capture()
    assert card._video_frames == len(encoder.written) == 7
    assert len(card._owner._viewer.hud_requests) == 3


def test_resizing_the_window_scales_later_video_frames(card, clock, encoder):
    """The encoder's size is fixed, so a resized window is fitted into it instead of being dropped."""
    card.start_video()
    card.capture()
    clock.now, card._owner._viewer.frame = 1 / 30, np.full((8, 8, 3), 255, dtype=np.uint8)
    card.capture()
    assert [len(data) for data in encoder.written] == [4 * 6 * 3] * 2 and any(encoder.written[1])


@pytest.mark.parametrize("close_error", [None, BrokenPipeError()])
def test_a_video_ffmpeg_could_not_finish_is_not_offered_for_saving(card, encoder, close_error):
    """A failing exit code, with or without a broken pipe, drops the clip and says so."""
    card.start_video()
    card.capture()
    encoder.code, encoder.close_error = 1, close_error
    card.stop_video()
    assert "failed" in card.message and not card.unsaved_video and not card._video_temp.exists()


def test_a_failed_save_keeps_the_clip_for_another_try(card, encoder, tmp_path):
    """An unusable folder is reported in the card, for Start too, and the clip can still be saved elsewhere."""
    card.start_video()
    card.capture()
    card.stop_video()
    (tmp_path / "file").touch()
    card.output_dir = str(tmp_path / "file")
    card.save_video()
    assert "Could not save" in card.message and card.unsaved_video
    card.start_video()
    assert "Could not start" in card.message and card.unsaved_video and not card.recording_video
    card.output_dir = str(tmp_path / "other")
    card.save_video()
    assert (tmp_path / "other" / "video" / "newton_0001.mp4").read_bytes() == b"clip" and not card.unsaved_video


def test_two_windows_record_to_different_temporary_clips(card, encoder):
    """Two Newton windows of one process can record into the same folder."""
    other = NewtonRecordingCard(card._owner)
    other.output_dir = card.output_dir
    card.start_video()
    other.start_video()
    assert card._video_temp != other._video_temp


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


def test_video_frames_follow_the_include_hud_option(card, clock, encoder):
    """Each video frame is read with the card's HUD choice, and Stop then Save keeps the clip."""
    card.video_hud = True
    card.start_video()
    card.capture()
    clock.now = 1 / 30
    card.capture()
    card.stop_video()
    assert card._owner._viewer.hud_requests == [True, True]
    assert [len(data) for data in encoder.written] == [4 * 6 * 3] * 2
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
