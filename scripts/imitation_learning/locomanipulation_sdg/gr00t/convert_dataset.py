# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert locomanipulation SDG HDF5 datasets to LeRobot (GNx) format with parquet, videos, and meta."""

import argparse
import glob
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import imageio_ffmpeg
import numpy as np
import pandas as pd
import tqdm
from scipy.spatial.transform import RigidTransform, Rotation


def pose_to_transform(pose: np.ndarray) -> RigidTransform:
    """Convert a 7D pose array (position + quaternion) to a RigidTransform.

    Args:
        pose: Pose array with shape (..., 7). First 3 elements are translation (x, y, z),
            last 4 are quaternion in scalar-last (x, y, z, w) order, matching Isaac Lab's
            current convention (see :attr:`isaaclab.assets.ArticulationData.body_link_pose_w`).

    Returns:
        RigidTransform representing the pose.
    """
    translation = pose[..., :3]
    rotation = Rotation.from_quat(pose[..., 3:])
    return RigidTransform.from_components(translation, rotation)


def pose_from_transform(transform: RigidTransform) -> np.ndarray:
    """Convert a RigidTransform to a 7D pose array.

    Args:
        transform: The rigid transform to convert.

    Returns:
        Pose array with shape (..., 7): translation (3) and quaternion (4) in scalar-last
        (x, y, z, w) order, matching Isaac Lab's current convention.
    """
    translation, rotation = transform.as_components()
    quat = rotation.as_quat()
    return np.concatenate([translation, quat], axis=-1)


def get_total_object_displacement(demo) -> float:
    """Compute the horizontal distance the object moved between start and end of a demo.

    Args:
        demo: HDF5 group or dict for one episode containing "locomanipulation_sdg_output_data"
            with "object_pose" array (N, 7).

    Returns:
        Euclidean distance in the xy-plane between first and last object position (meters).
    """
    object_pose = demo["locomanipulation_sdg_output_data"]["object_pose"]
    start_pose = object_pose[0]
    end_pose = object_pose[-1]
    distance = math.sqrt((start_pose[0] - end_pose[0]) ** 2 + (start_pose[1] - end_pose[1]) ** 2)
    return distance


def compute_relative_pose(target_pose: np.ndarray, base_pose: np.ndarray) -> np.ndarray:
    """Compute the pose of target relative to base.

    Args:
        target_pose: 7D pose (position + quat) of the target in world frame.
        base_pose: 7D pose (position + quat) of the base frame in world frame.

    Returns:
        7D pose of target expressed in base frame.
    """
    base_pose = pose_to_transform(base_pose)
    target_transform = pose_to_transform(target_pose)
    relative_pose = pose_from_transform(base_pose.inv() * target_transform)
    return relative_pose


def create_directory_structure(output_path: str, video_key: str = "observation.images.ego_view") -> None:
    """Create the required directory structure for GNx LeRobot format.

    Creates meta/, data/chunk-000/, and videos/chunk-000/<video_key>/ under output_path.

    Args:
        output_path: Root path for the converted dataset.
        video_key: Key used for the video subfolder (e.g. "observation.images.ego_view").
    """
    base_path = Path(output_path)

    (base_path / "meta").mkdir(parents=True, exist_ok=True)

    chunk_name = "chunk-000"
    (base_path / "data" / chunk_name).mkdir(parents=True, exist_ok=True)
    (base_path / "videos" / chunk_name / video_key).mkdir(parents=True, exist_ok=True)

    print(f"Created directory structure at {output_path}")


def _encoded_image_shape(shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Round each spatial dimension up to an even pixel count for YUV 4:2:0."""
    height, width, channels = shape
    return height + height % 2, width + width % 2, channels


def extract_video_from_images(images: np.ndarray, output_path: str, fps: float = 20.0) -> None:
    """Convert an image sequence to an MP4 video file.

    Args:
        images: Image array of shape (S, H, W, C) in RGB, uint8 or float in [0, 1].
        output_path: Path for the output MP4 file.
        fps: Frames per second for the output video.
    """
    if len(images.shape) != 4:  # Expected: [S, H, W, C]
        raise ValueError(f"Expected 4D image array [S, H, W, C], got shape {images.shape}")

    S, H, W, C = images.shape

    if not S or not H or not W or C != 3:
        raise ValueError(f"Expected nonempty RGB frames, got {images.shape}")

    if images.dtype != np.uint8:
        if images.dtype in [np.float32, np.float64]:
            if images.max() <= 1.0:
                images = (images * 255).astype(np.uint8)
            else:
                images = np.clip(images, 0, 255).astype(np.uint8)
        else:
            images = np.clip(images, 0, 255).astype(np.uint8)

    height, width, _ = _encoded_image_shape((H, W, C))
    output = Path(output_path)
    with TemporaryDirectory(dir=output.parent) as tmp:
        video = Path(tmp) / output.name
        writer = imageio_ffmpeg.write_frames(
            str(video), (width, height), fps=fps, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=1
        )
        try:
            next(writer)
            for frame in tqdm.tqdm(images):
                if height != H or width != W:
                    frame = np.pad(frame, ((0, height - H), (0, width - W), (0, 0)), mode="edge")
                writer.send(np.ascontiguousarray(frame))
        finally:
            writer.close()
        # Closing the pipe alone does not report a failure during the final encoder flush.
        if not video.is_file() or imageio_ffmpeg.count_frames_and_secs(str(video))[0] != S:
            raise RuntimeError(f"Incomplete video export for {output_path}")
        video.replace(output)
    print(f"Created video: {output_path}")


def create_modality_json(state: dict, action: dict) -> dict:
    """Build the modality.json structure for LeRobot format.

    Maps state and action key names to start/end indices in the concatenated state and
    action vectors, and adds fixed video and annotation keys.

    Args:
        state: Dict mapping state key names to arrays of shape (T, dim).
        action: Dict mapping action key names to arrays of shape (T, dim).

    Returns:
        Modality dict with "state", "action", "video", and "annotation" entries.
    """
    modality = {
        "state": {},
        "action": {},
        "video": {"ego_view": {"original_key": "observation.images.ego_view"}},
        "annotation": {
            "human.action.task_description": {"original_key": "annotation.human.action.task_description"},
            "human.validity": {"original_key": "annotation.human.validity"},
        },
    }

    index = 0
    for k, v in state.items():
        modality["state"][k] = {"start": index, "end": index + v.shape[1]}
        index = modality["state"][k]["end"]

    index = 0
    for k, v in action.items():
        modality["action"][k] = {"start": index, "end": index + v.shape[1]}
        index = modality["action"][k]["end"]

    return modality


def create_info_json(
    total_episodes: int,
    total_frames: int,
    state_dim: int,
    action_dim: int,
    fps: float = 20.0,
    image_shape: tuple[int, int, int] = (160, 256, 3),
    video_key: str = "observation.images.ego_view",
) -> dict:
    """Create the info.json file content for LeRobot dataset metadata.

    Args:
        total_episodes: Number of episodes in the dataset.
        total_frames: Total number of frames across all episodes.
        state_dim: Dimension of the concatenated state vector.
        action_dim: Dimension of the concatenated action vector.
        fps: Frames per second for video and timestamps.
        image_shape: (height, width, channels) for video feature.
        video_key: Key used for the video feature (e.g. "observation.images.ego_view").

    Returns:
        Dict suitable for writing to meta/info.json (codebase_version, features, paths, etc.).
    """
    features = {
        "observation.state": {
            "dtype": "float64",
            "shape": [state_dim],
            "names": [f"state_{i}" for i in range(state_dim)],
        },
        "action": {"dtype": "float64", "shape": [action_dim], "names": [f"action_{i}" for i in range(action_dim)]},
        "timestamp": {"dtype": "float64", "shape": [1]},
        "annotation.human.action.task_description": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "annotation.human.validity": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        video_key: {
            "dtype": "video",
            "shape": list(_encoded_image_shape(image_shape)),
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": fps,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        },
    }

    info = {
        "codebase_version": "v2.0",
        "robot_type": "custom",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 2,
        "total_videos": total_episodes,
        "total_chunks": 0,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": "0:100"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }

    return info


def _convert_dataset(input_dir: str, output_path: str) -> None:
    """Encode all eligible episodes and their metadata in a staging directory."""
    create_directory_structure(output_path)
    dataset_paths = glob.glob(os.path.join(input_dir, "*.hdf5"))

    total_episodes = 0
    total_frames = 0
    episodes_data = []

    image_shape = None
    fps = 20.0
    task_description = "Pick up and drop off the object"

    for dataset_path in dataset_paths:
        with h5py.File(dataset_path, "r") as dataset:
            for demo_name in dataset["data"].keys():
                demo = dataset["data"][demo_name]

                if get_total_object_displacement(demo) < 2.0:
                    continue

                base_pose = demo["locomanipulation_sdg_output_data"]["base_pose"]

                state = {
                    "left_hand_pose": compute_relative_pose(
                        np.concatenate([demo["obs"]["left_eef_pos"], demo["obs"]["left_eef_quat"]], axis=-1), base_pose
                    ),
                    "right_hand_pose": compute_relative_pose(
                        np.concatenate([demo["obs"]["right_eef_pos"], demo["obs"]["right_eef_quat"]], axis=-1),
                        base_pose,
                    ),
                    "left_hand_joint_positions": demo["obs"]["hand_joint_state"][:, 0:7],
                    "right_hand_joint_positions": demo["obs"]["hand_joint_state"][:, 7:14],
                    "object_pose": compute_relative_pose(
                        demo["locomanipulation_sdg_output_data"]["object_pose"], base_pose
                    ),
                    "goal_pose": compute_relative_pose(
                        demo["locomanipulation_sdg_output_data"]["base_goal_pose"], base_pose
                    ),
                    "end_fixture_pose": compute_relative_pose(
                        demo["locomanipulation_sdg_output_data"]["end_fixture_pose"], base_pose
                    ),
                }

                images = demo["obs"]["robot_pov_cam"]
                if image_shape is None:
                    image_shape = images.shape[1:]
                if images.shape != (len(base_pose), *image_shape):
                    raise ValueError(
                        f"Camera shape for {demo_name}: {images.shape}, expected {(len(base_pose), *image_shape)}"
                    )

                action = {
                    "left_hand_pose": compute_relative_pose(demo["actions"][:, 0:7], base_pose),
                    "right_hand_pose": compute_relative_pose(demo["actions"][:, 7:14], base_pose),
                    "left_hand_joint_positions": demo["actions"][:, 14:21],
                    "right_hand_joint_positions": demo["actions"][:, 21:28],
                    "base_velocity": demo["actions"][:, 28:31],
                    "base_height": demo["actions"][:, 31:32],
                }

                episode_duration = len(base_pose)

                timestamps = np.arange(episode_duration, dtype=np.float64) / fps
                state_concat = np.concatenate([v for v in state.values()], axis=-1)
                action_concat = np.concatenate([v for v in action.values()], axis=-1)

                parquet_data = {
                    "observation.state": state_concat.tolist(),
                    "action": action_concat.tolist(),
                    "timestamp": timestamps.tolist(),
                    "annotation.human.action.task_description": [0] * episode_duration,
                    "task_index": [0] * episode_duration,
                    "annotation.human.validity": [1] * episode_duration,
                    "episode_index": [total_episodes] * episode_duration,
                    "index": list(range(total_frames, total_frames + episode_duration)),
                }

                df = pd.DataFrame(parquet_data)
                parquet_path = Path(output_path) / "data" / "chunk-000" / f"episode_{total_episodes:06d}.parquet"
                df.to_parquet(parquet_path, index=False)

                video_path = (
                    Path(output_path)
                    / "videos"
                    / "chunk-000"
                    / "observation.images.ego_view"
                    / f"episode_{total_episodes:06d}.mp4"
                )
                extract_video_from_images(images[:], str(video_path), fps)

                episodes_data.append(
                    {
                        "episode_index": total_episodes,
                        "tasks": [task_description, "valid"],  # Task description and validity
                        "length": episode_duration,
                    }
                )

                total_episodes += 1
                total_frames += episode_duration

    if not total_episodes:
        raise ValueError("No eligible SDG episodes found for conversion.")

    state_dim = sum(v.shape[1] for v in state.values())
    action_dim = sum(v.shape[1] for v in action.values())

    modality_json = create_modality_json(state, action)

    with open(os.path.join(output_path, "meta", "modality.json"), "w") as f:
        json.dump(modality_json, f, indent=2)

    info_json = create_info_json(
        total_episodes=total_episodes,
        total_frames=total_frames,
        state_dim=state_dim,
        action_dim=action_dim,
        fps=fps,
        image_shape=image_shape,
    )

    with open(os.path.join(output_path, "meta", "info.json"), "w") as f:
        json.dump(info_json, f, indent=2)

    with open(os.path.join(output_path, "meta", "episodes.jsonl"), "w") as f:
        for episode in episodes_data:
            f.write(json.dumps(episode) + "\n")

    tasks_data = [{"task_index": 0, "task": task_description}, {"task_index": 1, "task": "valid"}]
    with open(os.path.join(output_path, "meta", "tasks.jsonl"), "w") as f:
        for task in tasks_data:
            f.write(json.dumps(task) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input_dir", type=str)
    parser.add_argument("output_path", type=str)

    args = parser.parse_args()

    destination = Path(args.output_path)
    destination.mkdir(parents=True, exist_ok=True)
    # Publish only after all videos, Parquet files and metadata have been validated and written.
    with TemporaryDirectory(dir=destination) as staging:
        _convert_dataset(args.input_dir, staging)
        for source in Path(staging).rglob("*"):
            if source.is_file():
                target = destination / source.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.replace(target)
