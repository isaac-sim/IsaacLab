# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Recording card of the Newton visualizer: starts and stops a clip with the ``--video`` recorder."""

from __future__ import annotations

import glob
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from isaaclab.envs.utils.video_recorder import VideoRecorder
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

if TYPE_CHECKING:
    from .newton_visualizer import NewtonVisualizerBase

logger = logging.getLogger(__name__)


class NewtonVideoCard:
    """Records the visualizer's view to an mp4 clip with :class:`~isaaclab.envs.utils.video_recorder.VideoRecorder`.

    The card only drives the recorder that ``--video`` uses: it builds a
    :class:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg` for the ``newton`` source, steps the recorder
    once per visualizer step, and closes it when the clip is full or **Stop and save** is pressed. Clip scheduling,
    encoding, and file naming (``<output_dir>/<prefix>_<index>.mp4``) are the recorder's.
    """

    def __init__(self, owner: NewtonVisualizerBase):
        """Create the card.

        Args:
            owner: Visualizer whose view is recorded.
        """
        self._owner = owner
        self.output_dir = "videos"
        """Folder of the clips. Relative paths resolve against the working directory."""
        self.prefix = "clip"
        """Start of every clip's file name."""
        self.video_length = 200
        """Number of simulation steps one clip captures."""
        self.frame_stride = 1
        """Capture one frame every this many steps."""
        self._recorder: VideoRecorder | None = None
        self._env: Any = None
        self._steps = 0
        self._started_at = 0.0
        self.message = ""
        """Outcome of the latest start or stop, shown under the buttons."""

    @property
    def recording(self) -> bool:
        """Whether a clip is being captured."""
        return self._recorder is not None

    def start(self) -> None:
        """Start a clip from the current step."""
        if self._recorder is not None:
            return
        owner = self._owner
        cfg = VideoRecorderCfg(
            source="newton",
            output_dir=self.output_dir,
            output_filename_prefix=self.prefix,
            video_length=max(1, int(self.video_length)),
            frame_stride=max(1, int(self.frame_stride)),
        )
        # The recorder reads the visualizers and the step time from the env it is bound to.
        self._env = SimpleNamespace(
            sim=SimpleNamespace(visualizers=[owner]),
            scene=SimpleNamespace(sensors={}),
            step_dt=1.0 / max(1, owner.cfg.window.fps),
            metadata={},
        )
        try:
            self._recorder = VideoRecorder(cfg, self._env)
        except (ImportError, RuntimeError, ValueError) as error:
            self.message = f"Cannot record: {error}"
            logger.warning("[NewtonVideoCard] %s", self.message)
            return
        self._steps = 0
        self._started_at = time.time()
        self.message = "Recording..."

    def stop(self) -> None:
        """Close the clip with the frames captured so far."""
        if self._recorder is None:
            return
        self._finish()

    def step(self, dt: float) -> None:
        """Advance the recorder by one visualizer step and close the clip once it is full.

        Args:
            dt: Simulation time of the step [s]; sets the playback rate of the clip.
        """
        if self._recorder is None:
            return
        self._env.step_dt = dt
        try:
            self._recorder.step()
        except Exception as error:  # noqa: BLE001 - a capture failure is shown in the card, not raised into the sim
            logger.exception("[NewtonVideoCard] Capturing a frame failed.")
            self._finish()
            self.message = f"Recording stopped: {error}"
            return
        self._steps += 1
        if self._steps >= self._recorder.cfg.video_length:
            self._finish()

    def close(self) -> None:
        """Save a clip that is still being captured."""
        self.stop()

    def _finish(self) -> None:
        recorder, self._recorder = self._recorder, None
        try:
            recorder.close()
        except Exception as error:  # noqa: BLE001 - encoding failures are shown in the card, not raised into the sim
            self.message = f"Saving failed: {error}"
            logger.exception("[NewtonVideoCard] Saving the clip failed.")
            return
        latest = self.latest_clip()
        self.message = f"Saved {latest}" if latest else "No frames were captured."

    def latest_clip(self) -> str:
        """Return the newest clip with this prefix written since the recording started, or an empty string."""
        clips = [
            path
            for path in Path(self.output_dir).glob(f"{glob.escape(self.prefix)}_*.mp4")
            if path.stat().st_mtime >= self._started_at
        ]
        clips.sort(key=lambda path: path.stat().st_mtime)
        return str(clips[-1]) if clips else ""

    def draw(self, imgui: Any) -> None:
        """Draw the card body: clip settings, the start and stop button, and the latest outcome."""
        disabled = self.recording
        imgui.begin_disabled(disabled)
        _, self.output_dir = imgui.input_text("Folder", self.output_dir)
        _, self.prefix = imgui.input_text("File Prefix", self.prefix)
        _, self.video_length = imgui.input_int("Length [steps]", self.video_length)
        _, self.frame_stride = imgui.input_int("Frame Stride", self.frame_stride)
        self.video_length, self.frame_stride = max(1, self.video_length), max(1, self.frame_stride)
        imgui.end_disabled()
        if self.recording:
            imgui.text_disabled(f"Step {self._steps} / {self._recorder.cfg.video_length}")
            if imgui.button("Stop and Save", imgui.ImVec2(-1, 0)):
                self.stop()
        elif imgui.button("Start Recording", imgui.ImVec2(-1, 0)):
            self.start()
        if self.message:
            imgui.text_wrapped(self.message)
