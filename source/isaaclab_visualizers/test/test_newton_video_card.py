# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Recording card, which drives the ``--video`` recorder from the Newton visualizer."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from isaaclab_visualizers.newton import newton_video_card
from isaaclab_visualizers.newton.newton_video_card import NewtonVideoCard


class _FakeRecorder:
    """Stands in for VideoRecorder: counts steps and records how it was built and closed."""

    instances: list = []

    def __init__(self, cfg, env):
        self.cfg, self.env, self.steps, self.closed = cfg, env, 0, False
        _FakeRecorder.instances.append(self)

    def step(self):
        self.steps += 1

    def close(self):
        self.closed = True


@pytest.fixture
def card(monkeypatch, tmp_path):
    monkeypatch.setattr(newton_video_card, "VideoRecorder", _FakeRecorder)
    _FakeRecorder.instances.clear()
    owner = SimpleNamespace(cfg=SimpleNamespace(window=SimpleNamespace(fps=30)))
    card = NewtonVideoCard(owner)
    card.output_dir, card.video_length = str(tmp_path), 3
    return card


def test_card_records_a_clip_through_the_video_recorder(card):
    """Start builds a ``newton``-source recorder from the card settings; the clip closes after its length."""
    card.start()
    recorder = _FakeRecorder.instances[0]
    assert (recorder.cfg.source, recorder.cfg.output_dir, recorder.cfg.video_length) == ("newton", card.output_dir, 3)
    assert recorder.env.sim.visualizers == [card._owner]
    for _ in range(2):
        card.step(0.02)
    assert card.recording and recorder.env.step_dt == 0.02
    card.step(0.02)
    assert not card.recording and recorder.closed and recorder.steps == 3


def test_card_stop_saves_the_partial_clip(card):
    """Stop closes the recorder early, and a second stop is a no-op."""
    card.start()
    card.step(0.02)
    card.stop()
    card.stop()
    assert not card.recording and _FakeRecorder.instances[0].closed


def test_card_reports_a_recorder_that_cannot_start(card, monkeypatch):
    """A missing video extra or visualizer source shows in the card and does not raise."""

    def fail(cfg, env):
        raise ImportError("moviepy is missing")

    monkeypatch.setattr(newton_video_card, "VideoRecorder", fail)
    card.start()
    assert not card.recording and "moviepy is missing" in card.message


def test_card_stops_and_reports_a_capture_failure(card):
    """A recorder that fails on a frame ends the clip and shows the error, instead of raising into the sim."""
    card.start()
    recorder = _FakeRecorder.instances[0]

    def fail():
        raise RuntimeError("no frame")

    recorder.step = fail
    card.step(0.02)
    assert not card.recording and recorder.closed and "no frame" in card.message


def test_card_does_not_report_a_clip_from_an_earlier_recording(card):
    """A file left by an earlier session is not shown as the clip that was just saved."""
    old = Path(card.output_dir) / "clip_0000.mp4"
    old.write_bytes(b"")
    os.utime(old, (1.0, 1.0))
    card.start()
    card.stop()
    assert card.message == "No frames were captured."
