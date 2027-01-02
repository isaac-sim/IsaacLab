# Copyright (c) 2024-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to convert HDF5 demonstration files to MP4 videos.

This script converts camera frames stored in HDF5 demonstration files to MP4 videos.
It supports multiple camera modalities including RGB, segmentation, and normal maps.
The output videos are saved in the specified directory with appropriate naming.

required arguments:
    --input_file         Path to the input HDF5 file.
    --output_dir         Directory to save the output MP4 files.

optional arguments:
    --input_keys         List of input keys to process from the HDF5 file.
                         (default: ["table_cam", "wrist_cam", "table_cam_segmentation",
                                    "table_cam_normals", "table_cam_shaded_segmentation", "table_cam_depth"])
    --video_height       Height of the output video in pixels. (default: 704)
    --video_width        Width of the output video in pixels. (default: 1280)
    --framerate          Frames per second for the output video. (default: 30)
    --demo_id            If provided, only export this specific demo_id. (default: None)
"""

import argparse
import os

import cv2
import h5py
import numpy as np

# Constants
DEFAULT_VIDEO_HEIGHT = 704
DEFAULT_VIDEO_WIDTH = 1280
DEFAULT_INPUT_KEYS = [
    "table_cam",
    "wrist_cam",
    "table_cam_segmentation",
    "table_cam_normals",
    "table_cam_shaded_segmentation",
    "table_cam_depth",
]
DEFAULT_FRAMERATE = 30
LIGHT_SOURCE = np.array([0.0, 0.0, 1.0])
MIN_DEPTH = 0.0
MAX_DEPTH = 1.5


def _convert_frame_to_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a video frame to the uint8 format expected by MP4 encoders."""
    if frame.dtype == np.uint8:
        return frame

    if np.issubdtype(frame.dtype, np.floating):
        # fmax maps NaN to black while bounding negative values.
        frame = np.minimum(np.fmax(frame, 0.0), 1.0)
        return (frame * 255.0).astype(np.uint8)

    return np.clip(frame, 0, 255).astype(np.uint8)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Convert HDF5 demonstration files to MP4 videos.")
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to the input HDF5 file containing demonstration data.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory path where the output MP4 files will be saved.",
    )

    parser.add_argument(
        "--input_keys",
        type=str,
        nargs="+",
        default=DEFAULT_INPUT_KEYS,
        help="List of input keys to process.",
    )
    parser.add_argument(
        "--video_height",
        type=int,
        default=DEFAULT_VIDEO_HEIGHT,
        help="Height of the output video in pixels.",
    )
    parser.add_argument(
        "--video_width",
        type=int,
        default=DEFAULT_VIDEO_WIDTH,
        help="Width of the output video in pixels.",
    )
    parser.add_argument(
        "--framerate",
        type=int,
        default=DEFAULT_FRAMERATE,
        help="Frames per second for the output video.",
    )
    parser.add_argument(
        "--demo_id",
        type=int,
        default=None,
        help="If provided, only export this specific demo_id.",
    )

    return parser.parse_args()


def _demo_id(name: str) -> int:
    """Sort numerically and reject names the MP4 importer would map to another demo."""
    demo_id = int(name.removeprefix("demo_"))
    if name != f"demo_{demo_id}":
        raise ValueError(f"Unexpected demonstration name: {name!r}")
    return demo_id


def write_demo_to_mp4(obs: h5py.Group, key: str, output_path: str, size: tuple[int, int], framerate: int):
    """Encode one observation stream at the requested (width, height)."""
    frames = obs[key.replace("shaded_segmentation", "segmentation")]
    normals = obs[key.replace("shaded_segmentation", "normals")] if "shaded_segmentation" in key else None
    is_depth = "depth" in key
    video = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), framerate, size, isColor=not is_depth)
    try:
        if not video.isOpened():
            raise RuntimeError(
                f"Could not open MP4 writer for '{output_path}' ({size[0]}x{size[1]} at {framerate} fps). "
                "Check the output path and whether your OpenCV build supports mp4v encoding."
            )
        for ix, frame in enumerate(frames):
            if is_depth:
                depth = (frame[..., 0] - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH)
                # Near objects are bright. Missing and out-of-range depths are black.
                frame = np.where(depth < 0.01, 0.0, 1.0 - depth)

            frame = _convert_frame_to_uint8(frame)
            if normals is not None:
                shade = 0.5 + (normals[ix] * LIGHT_SOURCE).sum(axis=-1) * 0.5
                frame = np.clip(shade[..., None] * frame[..., :3], 0, 255).astype(np.uint8)

            if not is_depth:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            video.write(cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC))
    finally:
        video.release()


def main():
    """Export observations from all recorded demonstrations or one selected by ID."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    size = (args.video_width, args.video_height)
    with h5py.File(args.input_file, "r") as f:
        demos = f["data"]
        print(f"Found {len(demos)} demonstrations in {args.input_file}")
        if args.demo_id is None:
            names = sorted(demos, key=_demo_id)
        else:
            names = [f"demo_{args.demo_id}"]
            print(f"Exporting only demo_id {args.demo_id}")

        for name in names:
            obs = demos[name]["obs"]
            for key in args.input_keys:
                output_path = os.path.join(args.output_dir, f"{name}_{key}.mp4")
                write_demo_to_mp4(obs, key, output_path, size, args.framerate)


if __name__ == "__main__":
    main()
