# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check that the GR00T converter produces the video stream advertised to LeRobot."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np
import pytest

av = pytest.importorskip("av", reason="requires the GR00T video encoder")
pytest.importorskip("pyarrow", reason="requires Parquet support")


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Create one eligible SDG episode and an earlier export with stale files."""
    # One frame beyond the keyframe interval, with no scene cuts to trigger extra keyframes.
    num_frames = 13
    with h5py.File(tmp_path / "demo.hdf5", "w") as recording:
        demo = recording.create_group("data/demo_0")
        pose = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (num_frames, 1))
        data = demo.create_group("locomanipulation_sdg_output_data")
        for key in ("base_pose", "object_pose", "base_goal_pose", "end_fixture_pose"):
            data[key] = pose
        data["object_pose"][-1, 0] = 3.0
        demo["actions"] = np.hstack((pose, pose, np.zeros((num_frames, 18))))
        obs = demo.create_group("obs")
        for side in ("left", "right"):
            obs[f"{side}_eef_pos"] = pose[:, :3]
            obs[f"{side}_eef_quat"] = pose[:, 3:]
        obs["hand_joint_state"] = np.zeros((num_frames, 14))
        images = np.zeros((num_frames, 17, 25, 3), dtype=np.uint8)
        images[..., 0] = 255
        obs["robot_pov_cam"] = images

    output = tmp_path / "out"
    for folder in ("meta", "videos", "data"):
        (output / folder).mkdir(parents=True)
        (output / folder / "stale").write_text("previous")
    (output / "meta/info.json").write_text("{}")
    (output / "README").touch()
    return tmp_path, output


def test_video_matches_lerobot_metadata(dataset: tuple[Path, Path]) -> None:
    """Round-trip an odd-sized RGB episode through the CLI and check the published dataset."""
    source, output = dataset
    script = Path(__file__).parents[1] / "convert_dataset.py"
    subprocess.run([sys.executable, str(script), str(source), str(output)], check=True)
    info = json.loads((output / "meta/info.json").read_text())
    video = info["features"]["observation.images.ego_view"]
    (path,) = (output / "videos").rglob("*.mp4")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == video["video_info"]["video.codec"] == "h264"
        assert stream.codec_context.pix_fmt == video["video_info"]["video.pix_fmt"] == "yuv420p"
        assert stream.average_rate == info["fps"] == 20
        frames = list(container.decode(video=0))
    assert len(frames) == info["total_frames"] == 13
    assert any(frame.key_frame for frame in frames[1:])
    rgb = frames[0].to_ndarray(format="rgb24")
    assert list(rgb.shape) == video["shape"] == [18, 26, 3]
    assert rgb[-1, -1, 0] > 220 and rgb[-1, -1, 2] < 20
    assert not list(output.rglob("stale"))
    assert (output / "README").exists()


@pytest.mark.parametrize("failure", ["encoder", "frame_count", "publish", "unrecognized"])
def test_failed_export_preserves_dataset(
    dataset: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Leave every directory and file intact if an export fails or the destination is unrecognized."""
    from scripts.imitation_learning.locomanipulation_sdg.gr00t import convert_dataset as converter

    source, output = dataset

    def snapshot() -> dict[Path, bytes | None]:
        return {path.relative_to(output): path.read_bytes() if path.is_file() else None for path in output.rglob("*")}

    if failure == "unrecognized":
        (output / "meta/info.json").unlink()
        error, message = FileExistsError, "unrecognized dataset"
    elif failure == "encoder":
        monkeypatch.setattr(av, "open", Mock(side_effect=RuntimeError("Encoder failed")))
        error, message = RuntimeError, "Encoder failed"
    elif failure == "frame_count":
        monkeypatch.setattr(converter.tqdm, "tqdm", lambda images: images[:-1])
        error, message = RuntimeError, "Incomplete video export"
    else:
        replace = Path.replace

        def interrupt_publish(path, target):
            if target == output / "videos" and (output / "data").exists():
                raise OSError("Publish interrupted")
            return replace(path, target)

        monkeypatch.setattr(Path, "replace", interrupt_publish)
        error, message = OSError, "Publish interrupted"
    before = snapshot()
    with pytest.raises(error, match=message):
        converter.convert_dataset(str(source), output)
    assert snapshot() == before
