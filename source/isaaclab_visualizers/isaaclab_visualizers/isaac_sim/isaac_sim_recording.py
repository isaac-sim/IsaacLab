# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recording section of the Isaac Sim viewer's Controls tab: screenshots and videos, with or without the HUD.

It follows the Newton viewer's Recording section (``newton_recording.py``): files land in ``<output_dir>/<kind>/``
with the same prefix, numbering and timestamp options, and a stopped video stays unsaved until Save keeps it.

* **Without the HUD**, Isaac Lab writes the frames it renders for the chosen camera (the Perspective Camera, a tracking
  camera, or a scene sensor), so the image has no panels or overlays. Video goes through ffmpeg.
* **With the HUD**, the client captures its own window (the panels, toolbar and viewport overlays), as the window
  shows it, and posts the image or the video chunks back. The desktop window grants the capture by itself; a browser
  asks which tab to share.

The host answers the client on its own thread, so every request is queued and :meth:`IsaacSimRecording.apply` runs
it on Isaac Lab's thread, like the other Controls edits.
"""

from __future__ import annotations

import base64
import logging
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from isaaclab.paths import ISAACLAB_ROOT

logger = logging.getLogger(__name__)

_MESSAGE_FAILED = ("failed", "Could not", "needs ffmpeg")


def resolve_output_dir(path: str) -> Path:
    """Return the absolute recording folder for ``path``.

    A relative path lands in the repository when running from a source checkout, wherever the run was started, and
    in the working directory otherwise, as in the Newton viewer.
    """
    folder = Path(path).expanduser()
    if folder.is_absolute():
        return folder
    return (ISAACLAB_ROOT if (ISAACLAB_ROOT / "source").is_dir() else Path.cwd()) / folder


def ffmpeg_executable() -> str | None:
    """Return an ffmpeg binary, preferring the one bundled with ``imageio-ffmpeg``."""
    try:
        import imageio_ffmpeg  # noqa: PLC0415

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _decode(data: str) -> bytes:
    """Bytes of a base64 string or ``data:`` URL the client posted."""
    return base64.b64decode(data.split(",", 1)[1] if data.startswith("data:") else data)


class IsaacSimRecording:
    """Screenshots and videos of the Isaac Sim viewer, with or without its HUD.

    Args:
        cfg: The output settings (:class:`~isaaclab_visualizers.isaac_sim.IsaacSimRecordingCfg`); edited on a copy.
        sources: Camera keys by label, in display order; the first is recorded by default. A key is what the
            visualizer passes to :meth:`capture` with each frame it renders.
        fps: Window update rate [Hz], the video frame rate when the config sets none.
    """

    def __init__(self, cfg: Any, sources: dict[str, str], fps: float):
        self.output_dir = cfg.output_dir
        self.filename_prefix = cfg.filename_prefix
        self.auto_increment = cfg.auto_increment
        self.timestamp = cfg.timestamp
        self._fps = cfg.video_fps or max(1, round(fps))
        self._sources = dict(sources)
        self.source = next(iter(self._sources), "")
        """Label of the camera recorded without the HUD: the one whose viewport tab is in front."""
        self.include_hud = False
        """Whether Capture and Start record the viewer window with its HUD instead of the camera's image."""
        self.screenshot_path = self.video_path = ""
        """Files written by the latest screenshot and the latest saved video."""
        self._screenshot_pending = False
        self._video: subprocess.Popen | bool | None = None
        """ffmpeg encoding the frames of a video without the HUD; ``True`` until its first frame fixes the size."""
        self._video_shape: tuple[int, int] | None = None
        self._video_frames = 0
        self._hud: Any = None
        """Open file receiving the client's video chunks while a video with the HUD records."""
        self._hud_path: Path | None = None
        self._unsaved_target: Path | None = None
        self._unsaved: Path | None = None
        """Stopped video that stays in a temporary file until :meth:`save_video` keeps it."""
        self._message = ""

    # State.

    @property
    def recording(self) -> str | None:
        """``"camera"`` or ``"hud"`` while a video records, else ``None``."""
        return "camera" if self._video is not None else "hud" if self._hud is not None else None

    # Isaac Lab's thread.

    def follow(self, key: str | None) -> None:
        """Record the camera of ``key`` (the first camera for ``None``), the one whose viewport tab is in front.

        A video keeps its camera until it stops, since the encoder takes one image size.
        """
        if self._video is not None:
            return
        self.source = next(
            (label for label, other in self._sources.items() if other == key), next(iter(self._sources), "")
        )

    def capture(self, key: str, image: Any, fresh: bool) -> None:
        """Record a rendered frame of camera ``key`` if the screenshot or video wants it.

        Args:
            key: The camera's key, as given in ``sources``.
            image: The frame, an RGB or RGBA image ``[H, W, C]`` (a Warp or NumPy array).
            fresh: Whether the frame is new; a video takes only new frames.
        """
        if key != self._sources.get(self.source) or not (self._screenshot_pending or self._video is not None):
            return
        frame = np.ascontiguousarray(np.asarray(image.numpy() if hasattr(image, "numpy") else image)[..., :3])
        if frame.dtype != np.uint8:
            frame = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
        if self._screenshot_pending:
            self._screenshot_pending = False
            self._write_png(lambda path: _save_png(frame, path))
        if self._video is not None and fresh:
            self._write_video_frame(frame)

    def apply(self, field: str, value: Any) -> None:
        """Apply one request of the Recording section."""
        if field == "screenshot":
            self._screenshot_pending = True
            self._message = f"Capturing the next frame of the {self.source}..."
        elif field == "hud_screenshot":
            self._write_png(lambda path: path.write_bytes(_decode(str(value))))
        elif field == "video_start":
            self.start_video()
        elif field == "video_stop":
            self.stop_video()
        elif field == "video_save":
            self.save_video()
        elif field == "hud_start":
            self.start_hud_video()
        elif field == "hud_chunk" and self._hud is not None:
            self._hud.write(_decode(str(value)))
        elif field == "hud_stop":
            self.stop_hud_video()
        elif field == "hud_error":
            self._message = f"Capture with HUD failed: {value}"
        elif field in ("output_dir", "filename_prefix"):
            setattr(self, field, str(value))
        elif field in ("auto_increment", "timestamp", "include_hud"):
            setattr(self, field, bool(value))

    def close(self) -> None:
        """Finish an open recording and keep it, as the Newton viewer does when its window closes."""
        self.stop_video()
        self.stop_hud_video()
        self.save_video()

    # Screenshots.

    def _write_png(self, write) -> None:
        path = self._output_path("screenshot", ".png")
        try:
            write(path)
        except Exception as exc:
            logger.exception("[IsaacSimRecording] Could not save the screenshot.")
            self._message = f"Screenshot failed: {exc}"
            return
        self.screenshot_path = str(path)
        self._message = f"Saved screenshot to {self.screenshot_path}"

    # Video without the HUD.

    def start_video(self) -> None:
        """Start writing the chosen camera's frames; the size is fixed by the first frame."""
        if self.recording:
            return
        if ffmpeg_executable() is None:
            self._message = (
                "Video without the HUD needs ffmpeg: install the 'video' extra (pip install 'isaaclab[video]')."
            )
            return
        self._discard_unsaved()
        self._video, self._video_frames, self._video_shape = True, 0, None
        self._message = f"Recording the {self.source}. Stop, then Save to keep it."

    def _write_video_frame(self, frame: np.ndarray) -> None:
        if self._video is True:
            height, width = frame.shape[:2]
            self._video_shape = (height, width)
            temp = self._temp_path(".mp4")
            self._video = subprocess.Popen(  # noqa: S603
                [
                    ffmpeg_executable(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{width}x{height}", "-r", str(self._fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(temp),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
            self._unsaved_target = temp
        if frame.shape[:2] != self._video_shape:
            return  # the camera changed size mid-recording; the encoder cannot take these frames
        try:
            self._video.stdin.write(frame.tobytes())
            self._video_frames += 1
        except (BrokenPipeError, OSError):
            self._message = "ffmpeg stopped unexpectedly; video recording failed."
            self._video = None

    def stop_video(self) -> None:
        """End the recording without the HUD; the clip stays unsaved until :meth:`save_video`."""
        video, self._video = self._video, None
        if video is None:
            return
        if video is True:
            self._message = "No frame was recorded: open the camera's viewport tab while recording."
            return
        video.stdin.close()
        video.wait()
        self._unsaved = self._unsaved_target
        self._message = f"Stopped after {self._video_frames} frames. Press Save to keep the video."

    # Video with the HUD.

    def start_hud_video(self) -> None:
        """Open the file the client's video chunks are appended to."""
        if self.recording:
            return
        self._discard_unsaved()
        self._hud_path = self._temp_path(".webm")
        self._hud = self._hud_path.open("wb")
        self._message = "Recording the window. Stop, then Save to keep it."

    def stop_hud_video(self) -> None:
        """Close the client's video; convert it to mp4 when ffmpeg is available. It stays unsaved until Save."""
        hud, self._hud = self._hud, None
        if hud is None:
            return
        hud.close()
        path = self._hud_path
        ffmpeg = ffmpeg_executable()
        if ffmpeg is not None:
            mp4 = path.with_suffix(".mp4")
            result = subprocess.run(  # noqa: S603
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
                capture_output=True,
            )  # fmt: skip
            if result.returncode == 0:
                path.unlink(missing_ok=True)
                path = mp4
        self._unsaved = path
        self._message = "Stopped. Press Save to keep the video."

    # Saving.

    @property
    def unsaved_video(self) -> bool:
        """Whether a stopped video waits for :meth:`save_video`."""
        return self._unsaved is not None

    def save_video(self) -> None:
        """Move the stopped video to its numbered file in the output folder."""
        temp, self._unsaved = self._unsaved, None
        if temp is None:
            return
        path = self._output_path("video", temp.suffix)
        os.replace(temp, path)
        self.video_path = str(path)
        self._message = f"Saved video to {self.video_path}"

    def _discard_unsaved(self) -> None:
        temp, self._unsaved = self._unsaved, None
        if temp is not None:
            temp.unlink(missing_ok=True)

    def _temp_path(self, suffix: str) -> Path:
        folder = resolve_output_dir(self.output_dir) / "video"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f".unsaved_video{suffix}"

    def _output_path(self, kind: str, suffix: str) -> Path:
        """Return the next file of ``kind`` from the output settings, creating its folder."""
        folder = resolve_output_dir(self.output_dir) / kind
        folder.mkdir(parents=True, exist_ok=True)
        name = self.filename_prefix or "isaac_sim"
        if self.timestamp:
            name = f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
        if not self.auto_increment:
            return folder / f"{name}{suffix}"
        pattern = re.compile(rf"^{re.escape(name)}_(\d+)\.(png|mp4|webm)$")
        indices = [int(match.group(1)) for file in folder.iterdir() if (match := pattern.match(file.name))]
        return folder / f"{name}_{max(indices, default=0) + 1:04d}{suffix}"

    # Host thread.

    def controls(self) -> list[dict[str, Any]]:
        """The section's controls, laid out like the Newton viewer's Recording section."""
        recording = self.recording
        hud = self.include_hud
        # One setting for screenshots and videos, shown to the right of each section's buttons.
        include_hud = {
            "id": "recording.include_hud",
            "type": "bool",
            "label": "Include HUD",
            "value": hud,
            "disabled": recording is not None,
            "inline": True,
            "tip": "Capture the viewer window as shown, with its panels, instead of the camera's image",
        }
        controls: list[dict[str, Any]] = [
            {"type": "heading", "label": "Screenshot (.png)"},
            {
                "id": "recording.hud_screenshot" if hud else "recording.screenshot",
                "type": "button",
                "label": "Capture",
                **({"action": "hud-screenshot"} if hud else {}),
                "tip": "Save the viewer window as shown" if hud else f"Save the {self.source}'s next frame",
            },
            include_hud,
            {"type": "heading", "label": "Video (.mp4)"},
        ]
        if recording == "camera":
            controls.append({"id": "recording.video_stop", "type": "button", "label": "Stop", "tip": "Stop recording"})
            controls.append(include_hud)
            controls.append({"type": "error", "label": f"REC  {self._video_frames / self._fps:.1f} s"})
        elif recording == "hud":
            controls.append({"id": "recording.hud_stop", "type": "button", "label": "Stop", "action": "hud-video-stop"})
            controls.append(include_hud)
            controls.append({"type": "error", "label": "REC  window"})
        else:
            controls += [
                {
                    "id": "recording.hud_start" if hud else "recording.video_start",
                    "type": "button",
                    "label": "Start",
                    **({"action": "hud-video-start"} if hud else {}),
                    "tip": ("Record the viewer window as shown" if hud else f"Record the {self.source}; needs ffmpeg")
                    + ". Replaces an unsaved video",
                },
                {
                    "id": "recording.video_save",
                    "type": "button",
                    "label": "Save",
                    "disabled": not self.unsaved_video,
                    "inline": True,
                    "tip": "Keep the stopped video in the output folder",
                },
                include_hud,
            ]
            if self.unsaved_video:
                controls.append({"type": "warning", "label": "Unsaved video"})
        controls += [
            {"type": "heading", "label": "Output"},
            {
                "id": "recording.output_dir",
                "type": "string",
                "label": "Folder",
                "value": self.output_dir,
                "tip": f"Root folder, currently {resolve_output_dir(self.output_dir)}; files go to <folder>/video"
                " and <folder>/screenshot",
            },
            {"id": "recording.filename_prefix", "type": "string", "label": "Prefix", "value": self.filename_prefix},
            {
                "id": "recording.auto_increment",
                "type": "bool",
                "label": "Auto-number",
                "value": self.auto_increment,
                "tip": "Add _0001, _0002, ... so a new recording never overwrites an earlier one",
            },
            {
                "id": "recording.timestamp",
                "type": "bool",
                "label": "Timestamp",
                "value": self.timestamp,
                "tip": "Add the start date and time to the file name",
            },
        ]
        if self._message:
            failed = any(word in self._message for word in _MESSAGE_FAILED)
            kind = "error" if failed else "info" if self._message.startswith("Saved") else "note"
            controls.append({"type": kind, "label": self._message})
        return controls


def _save_png(frame: np.ndarray, path: Path) -> None:
    from PIL import Image  # noqa: PLC0415

    Image.fromarray(frame).save(path)
