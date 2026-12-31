# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The Recording card of the Newton visualizer: video clips and screenshots of the window, with or without the HUD."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from isaaclab.paths import ISAACLAB_ROOT

if TYPE_CHECKING:
    from .newton_visualizer import NewtonVisualizerBase

logger = logging.getLogger(__name__)

_RED = (1.0, 0.35, 0.35, 1.0)
_YELLOW = (1.0, 0.8, 0.2, 1.0)
_GREEN = (0.45, 0.9, 0.5, 1.0)


def resolve_output_dir(path: str) -> Path:
    """Return the absolute recording folder for ``path``.

    A relative path lands in the repository when running from a source checkout, wherever the run was started, and
    in the working directory otherwise, such as with an installed wheel. A ``~name`` of an unknown user is a plain
    folder name.
    """
    folder = Path(path)
    with contextlib.suppress(RuntimeError):  # the user is still typing, or there is no such user
        folder = folder.expanduser()
    if folder.is_absolute():
        return folder
    return (ISAACLAB_ROOT if (ISAACLAB_ROOT / "source").is_dir() else Path.cwd()) / folder


def _open_in_file_manager(folder: Path) -> None:
    """Open ``folder`` in the file manager of the machine running the simulation, without waiting for it."""
    if sys.platform == "win32":
        os.startfile(folder)
        return
    subprocess.Popen(
        ["open" if sys.platform == "darwin" else "xdg-open", str(folder)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # Ctrl+C in the terminal must not close the file manager
    )


def _ffmpeg_executable() -> str | None:
    """Return an ffmpeg binary, preferring the one bundled with ``imageio-ffmpeg`` (the ``video`` extra)."""
    try:
        import imageio_ffmpeg  # noqa: PLC0415

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _tooltip(imgui: Any, text: str) -> None:
    """Show ``text`` while the last item is hovered, including when it is disabled."""
    if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
        imgui.set_tooltip(text)


def _fit_frame(frame: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Scale ``frame`` to fit ``shape`` (height, width), centered on black, keeping its aspect ratio."""
    from PIL import Image, ImageOps  # noqa: PLC0415

    image = Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))
    return np.asarray(ImageOps.pad(image, (shape[1], shape[0])))


class NewtonRecordingCard:
    """Records the Newton window to an mp4 clip or a png screenshot.

    * **Video** streams the displayed frames to an ``mp4`` through ffmpeg, like ``--video``. Stop ends the capture and
      Save keeps the clip in the output folder. The clip plays in real time, however fast the window updates.
    * **Screenshot** saves the next displayed frame as a png.

    Each has an **Include HUD** option: off records the view alone, on records the window as displayed, with its panels.
    """

    def __init__(self, owner: NewtonVisualizerBase):
        """Create the card.

        Args:
            owner: Visualizer whose window is recorded.
        """
        self._owner = owner
        self.output_dir = "recordings"
        """Root folder; files go to ``<folder>/video`` and ``<folder>/screenshot``."""
        self.prefix = "newton"
        """Start of every file name."""
        self.auto_increment = True
        """Whether ``_0001``, ``_0002``, ... keeps a new file from overwriting an earlier one."""
        self.timestamp = False
        """Whether the start date and time is added to the file name."""
        self.video_hud = False
        """Whether video frames include the HUD."""
        self.screenshot_hud = False
        """Whether screenshots include the HUD."""
        self.video_path = self.screenshot_path = ""
        """Files written by the latest video and screenshot."""
        self._video: subprocess.Popen | bool | None = None
        """None when idle, ``True`` until the first frame opens the encoder, then the encoder process."""
        self._video_temp: Path | None = None
        self._video_unsaved: Path | None = None
        """Finished clip that stays in a temporary file until :meth:`save_video` keeps it."""
        self._video_frames = 0
        self._video_rate = 0
        self._video_start = 0.0
        self._video_shape: tuple[int, int] | None = None
        self._screenshot_pending = False
        self.message = ""
        """Outcome of the latest action, shown under the buttons."""

    @property
    def recording_video(self) -> bool:
        """Whether video frames are being written."""
        return self._video is not None

    @property
    def unsaved_video(self) -> bool:
        """Whether a stopped video is waiting for :meth:`save_video`."""
        return self._video_unsaved is not None

    def draw(self, imgui: Any) -> None:
        """Draw the card body: screenshot, video, output settings, and the latest outcome."""
        self._draw_screenshot(imgui)
        self._draw_video(imgui)
        self._draw_output(imgui)
        if self.message:
            failed = any(word in self.message for word in ("failed", "Could not", "needs ffmpeg", "stopped"))
            color = _GREEN if self.message.startswith("Saved") else _RED if failed else None
            if color is None:
                imgui.text_wrapped(self.message)
            else:
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(*color))
                imgui.text_wrapped(self.message)
                imgui.pop_style_color()

    def _draw_video(self, imgui: Any) -> None:
        imgui.separator_text("Video (.mp4)")
        if self.recording_video:
            if imgui.button("Stop##video"):
                self.stop_video()
            _tooltip(imgui, "Stop recording. Press Save to keep the video")
        else:
            if imgui.button("Start##video"):
                self.start_video()
            _tooltip(imgui, "Record the window like --video; needs ffmpeg. Starting replaces an unsaved video.")
            imgui.same_line()
            saveable = self.unsaved_video  # Saving clears it mid-frame, so the disabled scope must not re-read it.
            imgui.begin_disabled(not saveable)
            if imgui.button("Save##video"):
                self.save_video()
            imgui.end_disabled()
            _tooltip(imgui, "Keep the stopped video in the output folder")
        imgui.same_line()
        imgui.begin_disabled(self.recording_video)
        _, self.video_hud = imgui.checkbox("Include HUD##video", self.video_hud)
        imgui.end_disabled()
        _tooltip(imgui, "Record the window with its panels, as displayed, instead of the view alone")
        elapsed = f"{self._video_frames / max(self._video_rate, 1):.2f} s ({self._video_frames} frames)"
        if self.recording_video:
            imgui.text_colored(imgui.ImVec4(*_RED), f"REC  {elapsed}")
        elif self.unsaved_video:
            imgui.text_colored(imgui.ImVec4(*_YELLOW), f"Unsaved  {elapsed}")

    def _draw_screenshot(self, imgui: Any) -> None:
        imgui.separator_text("Screenshot (.png)")
        if imgui.button("Capture##screenshot"):
            self.request_screenshot()
        _tooltip(imgui, "Save the next displayed frame to the output folder")
        imgui.same_line()
        _, self.screenshot_hud = imgui.checkbox("Include HUD##screenshot", self.screenshot_hud)
        _tooltip(imgui, "Capture the window with its panels, as displayed, instead of the view alone")

    def _draw_output(self, imgui: Any) -> None:
        imgui.separator_text("Output")
        _, self.output_dir = imgui.input_text("Folder##recording", self.output_dir)
        _tooltip(
            imgui,
            f"Root folder, currently {resolve_output_dir(self.output_dir)}. Files go to <folder>/video and"
            " <folder>/screenshot",
        )
        _, self.prefix = imgui.input_text("Prefix##recording", self.prefix)
        _tooltip(imgui, "Start of each file name, such as newton_0001.png. Left empty, it is 'newton'")
        if imgui.button("Open Folder##recording"):
            self.open_folder()
        _tooltip(imgui, "Show the output folder in the file manager of the machine running the simulation")
        _, self.auto_increment = imgui.checkbox("Auto-number", self.auto_increment)
        _tooltip(imgui, "Add _0001, _0002, ... so a new file never overwrites an earlier one")
        imgui.same_line()
        _, self.timestamp = imgui.checkbox("Timestamp", self.timestamp)
        _tooltip(imgui, "Add the start date and time to the file name")

    def _output_path(self, kind: str, suffix: str) -> Path:
        """Return the next file of ``kind`` from the output settings, creating its folder."""
        folder = resolve_output_dir(self.output_dir) / kind
        folder.mkdir(parents=True, exist_ok=True)
        name = self.prefix or "newton"
        if self.timestamp:
            name = f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
        if not self.auto_increment:
            return folder / f"{name}{suffix}"
        pattern = re.compile(rf"^{re.escape(name)}_(\d+){re.escape(suffix)}$")
        indices = [int(match.group(1)) for file in folder.iterdir() if (match := pattern.match(file.name))]
        return folder / f"{name}_{max(indices, default=0) + 1:04d}{suffix}"

    def open_folder(self) -> None:
        """Show the output folder in the file manager, creating the folder first."""
        folder = resolve_output_dir(self.output_dir)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            _open_in_file_manager(folder)
        except OSError as error:  # no permission, or no file manager, such as in a container
            self.message = f"Could not open {folder}: {error}"

    def start_video(self) -> None:
        """Start writing the displayed frames to a temporary clip; the size is fixed by the first frame."""
        if self._video is not None:
            return
        if _ffmpeg_executable() is None:
            self.message = "Video needs ffmpeg: install it or the 'video' extra."
            return
        folder = resolve_output_dir(self.output_dir) / "video"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            self._discard_unsaved_video()
        except OSError as error:
            self.message = f"Could not start the video: {error}"
            return
        self._video_frames, self._video_shape = 0, None
        self._video_rate = max(1, round(self._owner.cfg.window.fps))
        # Per process and window, so neither runs nor windows that share a folder overwrite each other's clip.
        self._video_temp = folder / f".unsaved_video_{os.getpid()}_{id(self):x}.mp4"
        self._video = True  # Opened on the first frame, once the framebuffer size is known.
        self.message = "Recording video. Stop, then Save to keep it."

    def stop_video(self) -> None:
        """End the capture. The clip stays in a temporary file until :meth:`save_video` keeps it."""
        video, self._video = self._video, None
        if video is None:
            return
        if video is True:
            self.message = "No frame was recorded."
            return
        with contextlib.suppress(OSError):  # ffmpeg already exited; its exit code tells why
            video.stdin.close()
        code = video.wait()
        if code:
            with contextlib.suppress(OSError):
                self._video_temp.unlink(missing_ok=True)
            self.message = f"Video failed: ffmpeg exited with code {code}. See the terminal."
            return
        self._video_unsaved = self._video_temp
        self.message = f"Stopped after {self._video_frames} frames. Press Save to keep the video."

    def save_video(self) -> None:
        """Move the stopped video to its numbered file in the output folder."""
        temp = self._video_unsaved
        if temp is None:
            return
        try:
            path = self._output_path("video", ".mp4")
            shutil.move(temp, path)  # the folder may have changed to another disk since Start
        except OSError as error:
            logger.exception("[NewtonRecordingCard] Could not save the video; it is still at %s.", temp)
            self.message = f"Could not save the video: {error}"
            return
        self._video_unsaved = None
        self.video_path = str(path)
        self.message = f"Saved {self._video_frames} frames to {self.video_path}"

    def _discard_unsaved_video(self) -> None:
        if self._video_unsaved is not None:
            self._video_unsaved.unlink(missing_ok=True)
            self._video_unsaved = None

    def request_screenshot(self) -> None:
        """Save the next displayed frame as a numbered png in the output folder."""
        self._screenshot_pending = True

    def capture(self) -> None:
        """Record the frame that was just displayed; call once per window update."""
        if self._video is None and not self._screenshot_pending:
            return
        try:
            if self._video is not None and (count := self._due_video_frames()):
                self._write_video_frame(self._read_frame(self.video_hud), count)
            if self._screenshot_pending:
                self._screenshot_pending = False
                self._write_screenshot(self._read_frame(self.screenshot_hud))
        except Exception as error:  # noqa: BLE001 - a capture failure is shown in the card, not raised into the sim
            logger.exception("[NewtonRecordingCard] Capturing a frame failed.")
            self._screenshot_pending = False
            self.stop_video()
            self.message = f"Capture failed: {error}"

    def _read_frame(self, hud: bool) -> np.ndarray:
        """Return the displayed frame, with the HUD or as the view alone."""
        viewer = self._owner._viewer
        frame = viewer.get_frame(render_ui=hud).numpy()
        rect = viewer.renderer._workspace_rect
        if hud or rect is None or viewer._scene_rendered:
            return frame
        # Newton redraws only its own scene at window size. An RTX, sensor or paused image stays in the docked viewport,
        # whose rectangle has a bottom-left origin.
        x, y, width, height = rect
        bottom = frame.shape[0] - y
        return frame[max(bottom - height, 0) : bottom, x : x + width]

    def _due_video_frames(self) -> int:
        """Return how often to write the next frame so the clip keeps real time, 0 when the window is ahead of it."""
        now = time.monotonic()
        if self._video is True:
            self._video_start = now
        return round((now - self._video_start) * self._video_rate) + 1 - self._video_frames

    def _write_video_frame(self, frame: np.ndarray, count: int) -> None:
        if self._video is True:
            height, width = frame.shape[:2]
            self._video_shape = (height, width)
            self._video = subprocess.Popen(  # noqa: S603
                [
                    _ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", str(self._video_rate), "-i", "-",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(self._video_temp),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        if frame.shape[:2] != self._video_shape:
            frame = _fit_frame(frame, self._video_shape)  # the window was resized; the encoder's size is fixed
        data = np.ascontiguousarray(frame).tobytes()
        try:
            for _ in range(count):
                self._video.stdin.write(data)
                self._video_frames += 1
        except (BrokenPipeError, OSError):
            self._abort_video()
            self.message = "ffmpeg stopped unexpectedly; video recording ended."

    def _abort_video(self) -> None:
        """End a capture whose encoder died: reap the process and drop the partial clip."""
        video, self._video = self._video, None
        if video is not None and video is not True:  # an encoder process, not the pending-first-frame marker
            with contextlib.suppress(OSError):
                video.stdin.close()
            video.wait()
        if self._video_temp is not None:
            self._video_temp.unlink(missing_ok=True)

    def _write_screenshot(self, frame: np.ndarray) -> None:
        from PIL import Image  # noqa: PLC0415

        try:
            path = self._output_path("screenshot", ".png")
            Image.fromarray(np.ascontiguousarray(frame[..., :3], dtype=np.uint8)).save(path)
        except Exception as error:  # noqa: BLE001
            logger.exception("[NewtonRecordingCard] Could not save the screenshot.")
            self.message = f"Screenshot failed: {error}"
            return
        self.screenshot_path = str(path)
        self.message = f"Saved screenshot to {self.screenshot_path}"

    def close(self) -> None:
        """Keep a video that was running or stopped but not yet saved; a failure is logged, not raised."""
        try:
            self.stop_video()
            self.save_video()
        except Exception:  # noqa: BLE001 - closing the visualizer must finish its other cleanup
            logger.exception("[NewtonRecordingCard] Could not keep the video on close.")
